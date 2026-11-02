"""Sticky load balancer in front of several identical vLLM servers (one replica per GPU).

Every request of one task (same first user message) goes to the same replica, so vLLM's prefix
cache keeps the growing conversation. A new task goes to the replica with the fewest tasks in
flight. evals/baseline.py starts it.
  python lb_proxy.py <port> <backend_port> [<backend_port> ...]
"""
import asyncio
import hashlib
import json
import sys
import time

import aiohttp
from aiohttp import web

PORT = int(sys.argv[1])
BACKENDS = [f'http://127.0.0.1:{p}' for p in sys.argv[2:]]
IDLE_S = 3600          # forget a task after this long without a request
sticky = {}            # task key -> [backend index, last request time]
inflight = [0] * len(BACKENDS)


def task_key(body):
    for m in body.get('messages') or []:
        if m.get('role') == 'user':
            return hashlib.sha1(json.dumps(m.get('content'), sort_keys=True).encode()).hexdigest()
    return None


def pick(key):
    now = time.time()
    for k in [k for k, (_, t) in sticky.items() if now - t > IDLE_S]:
        del sticky[k]
    if key in sticky:
        sticky[key][1] = now
        return sticky[key][0]
    load = [0] * len(BACKENDS)
    for b, _ in sticky.values():
        load[b] += 1
    b = min(range(len(BACKENDS)), key=lambda i: (load[i], inflight[i]))
    if key:
        sticky[key] = [b, now]
    return b


async def forward(request):
    raw = await request.read()
    b = 0
    if request.method == 'POST' and raw:
        try:
            b = pick(task_key(json.loads(raw)))
        except ValueError:
            b = pick(None)
    inflight[b] += 1
    try:
        headers = {k: v for k, v in request.headers.items() if k.lower() not in ('host', 'content-length')}
        async with request.app['session'].request(request.method, BACKENDS[b] + request.path_qs,
                                                  data=raw, headers=headers) as r:
            resp = web.StreamResponse(status=r.status, headers={
                k: v for k, v in r.headers.items()
                if k.lower() not in ('content-length', 'transfer-encoding', 'content-encoding', 'connection')})
            await resp.prepare(request)
            async for chunk in r.content.iter_any():
                await resp.write(chunk)
            await resp.write_eof()
            return resp
    finally:
        inflight[b] -= 1


async def health(request):
    s = request.app['session']

    async def ok(u):
        try:
            async with s.get(u + '/health', timeout=aiohttp.ClientTimeout(total=10)) as r:
                return r.status == 200
        except Exception:
            return False
    up = await asyncio.gather(*(ok(u) for u in BACKENDS))
    # Healthy while every replica is up (baseline.py checks this)
    return web.Response(status=200 if all(up) else 503, text=json.dumps(up))


async def stats(request):
    load = [0] * len(BACKENDS)
    for b, _ in sticky.values():
        load[b] += 1
    return web.json_response({'tasks': load, 'inflight': inflight})


async def on_startup(app):
    app['session'] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None),
                                           connector=aiohttp.TCPConnector(limit=0))


async def on_cleanup(app):
    await app['session'].close()


app = web.Application(client_max_size=256 * 1024 ** 2)
app.on_startup.append(on_startup)
app.on_cleanup.append(on_cleanup)
app.router.add_get('/health', health)
app.router.add_get('/lb_stats', stats)
app.router.add_route('*', '/{tail:.*}', forward)
web.run_app(app, host='0.0.0.0', port=PORT, access_log=None)
