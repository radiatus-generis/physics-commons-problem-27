#!/bin/sh
set -eu
umask 077
state=/tmp/opb-mitm
mkdir -p "$state"
cd /opt/opb-egress
# Mitmproxy runs outside the agent's namespaces and never shares its private
# key. The public certificate and the proxy socket are the only shared files.
start_proxy() {
    mitmdump -q -s /opt/opb-egress/egress_filter.py \
      --listen-host "$1" --listen-port "$2" \
      --set "confdir=$state" --set connection_strategy=lazy \
      --set upstream_cert=false --set rawtcp=false --set termlog_verbosity=error
}
if [ "${1:-}" = tcp ]; then
    exec mitmdump -q -s /opt/opb-egress/egress_filter.py \
      --listen-host "$2" --listen-port 0 --set "confdir=$state" \
      --set connection_strategy=lazy --set upstream_cert=false \
      --set rawtcp=false --set termlog_verbosity=error
fi

rm -f /run/opb-egress/ca.pem /run/opb-egress/proxy.sock
start_proxy 127.0.0.1 3128 &
proxy=$!
trap 'kill "$proxy" "${relay:-$proxy}" 2>/dev/null || true' EXIT INT TERM
for _ in $(seq 1 60); do
    test ! -s "$state/port" || break
    kill -0 "$proxy"
    sleep 1
done
install -m 0644 "$state/mitmproxy-ca-cert.pem" /run/opb-egress/ca.pem
python3 /opt/opb-egress/opb_proxy_relay.py sidecar &
relay=$!
while kill -0 "$proxy" && kill -0 "$relay"; do sleep 1; done
exit 1
