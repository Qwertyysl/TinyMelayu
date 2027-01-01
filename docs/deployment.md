# Installation on a server

The systemd units were checked for syntax but never started on a real server. The program, its graceful stop and the update script were run
by hand.

Any 64-bit Linux on x86-64 or ARM64. Memory: the 4-bit model takes about 100 MB with four workers and 60 MB with one; leave room for long texts.

```sh
cargo build --release
sudo install -m 755 target/release/nusatts /usr/local/bin/
sudo install -D -m 755 scripts/get-model.sh /usr/local/lib/nusatts/get-model.sh
sudo install -D -m 644 models/nusatts.ntts /var/lib/nusatts/nusatts.ntts
sudo install -m 644 deploy/nusatts*.service deploy/nusatts*.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now nusatts
curl localhost:8080/health
```

Settings are in `nusatts.service`: `--workers` (at most the number of cores), `--queue`, `--listen`, `MemoryMax`.

## Always the newest voice

```sh
sudo apt install curl jq
sudo systemctl enable --now nusatts-update.timer
```

Every night it looks for a new revision, and replaces the model and restarts the service only if the new one is whole, can be converted and speaks.
Otherwise the old one stays and `systemctl status nusatts-update` says why. It also stops if the licence changes. The model before the last
change is kept as `nusatts.ntts.previous`.

It cannot judge how a new revision *sounds*. Whoever wants to listen first leaves the timer off, and runs `get-model.sh --check` now and then. A
wholly new kind of model, from this publisher or another, needs changes to the converter and the engine. `--check` lists the publisher's newest.

**Memory of an update:** making the 4-bit model takes 950 MB for about a minute, much more than speaking does. On a server with 1 GB, set
`PRECISION=q8` in `nusatts-update.service` (peak 445 MB, one second), or run `get-model.sh` on another machine and copy the file. The unit's `MemoryMax`
stops an update that grows beyond its share; the old model then stays.

## Open to the internet

The service speaks plain HTTP on 127.0.0.1. Put Caddy or nginx with TLS in front, and set a key:

```sh
echo "NUSATTS_API_KEY=$(openssl rand -hex 24)" | sudo install -m 600 /dev/stdin /etc/nusatts.env
sudo systemctl restart nusatts
```

Clients then send `Authorization: Bearer <key>`. For streaming, nginx needs `proxy_buffering off`. There is no limit for each client; set one in
the proxy.

The full-duplex WebSocket needs, in nginx, `proxy_http_version 1.1`, `proxy_set_header Upgrade $http_upgrade`, `proxy_set_header Connection upgrade`
and `proxy_set_header Host $host`. Caddy needs nothing. For conversations, set `--workers` to the number of people spoken to at once (up to about
four for each core) and `MemoryMax` to 100 MB plus 25 MB for each worker. The microphone on the page at `/` works only on localhost or with
HTTPS.

## One program for any distribution, and ARM64

```sh
rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl
export RUSTFLAGS="-C linker=rust-lld -C link-self-contained=yes"
cargo build --release --target x86_64-unknown-linux-musl --target aarch64-unknown-linux-musl
```

These are static programs, built without a C compiler. They are about a tenth slower than the usual build.
