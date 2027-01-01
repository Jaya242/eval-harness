# Hosting the web page

`evalharness serve --hosted` is the public mode of the comparison page. Every visitor pastes their **own** API key; the server never uses a key of its own, so you pay nothing for their runs and there is nothing of yours to leak. The demo tab needs no key at all.

## Deploy on Render (free)

1. Push this repository to GitHub (it already is) and sign in at render.com with GitHub.
2. **New > Blueprint**, pick this repository. Render reads `render.yaml` and proposes one web service, `evalguard-verify`. Click **Apply**.
3. Wait for the build (a few minutes). Render gives you an `https://evalguard-verify-xxxx.onrender.com` address with HTTPS.
4. Open it and check the demo tab. Then run a small test with your own key (3 claim pairs, 1 run).

The free plan sleeps after about 15 minutes without visitors and takes up to a minute to wake, so open the link yourself a minute before sharing it or recording a demo. Paid plans stay awake.

Any host that can run `pip install ".[web]"` and then `evalharness serve --hosted --host 0.0.0.0 --port $PORT` behind HTTPS works the same way (Railway, Fly.io, a small VPS with a reverse proxy).

## What the server does and does not do

- **Keys:** sent in one request body, held in memory until the model clients exist, then dropped. Not stored, not logged (the server logs nothing), not returned to the browser. HTTPS is required, because the key travels in that request.
- **Papers:** held in memory for the run and discarded with the job after an hour. Visitors should know the paper passes through your server on its way to the provider they choose.
- **Limits per run:** 10 MB paper, 3 models, 10 claim pairs, 3 runs, 150 calls; 2 runs at a time on the whole server. A busy server answers "try again in a few minutes".
- **No login and no per-visitor rate limit.** Visitors spend their own provider quota, but a flood of requests can still tie up the small server. If you see abuse, put the service behind Cloudflare or add a rate limit at the proxy.
- Jobs live in memory, so a restart (or the free plan's sleep) ends any run in progress.

## Try the hosted mode locally

```bash
pip install -e ".[web]"
evalharness serve --hosted
# http://127.0.0.1:8765/ : every key field is now required
```
