#!/bin/sh
set -eu
install -m 0644 /run/opb-egress/ca.pem /usr/local/share/ca-certificates/opb-egress.crt
update-ca-certificates
python3 /opt/opb/opb_proxy_relay.py &
relay=$!
for _ in $(seq 1 15); do
    if python3 -c 'import socket; socket.create_connection(("127.0.0.1", 3128), 1).close()' 2>/dev/null; then
        exec "$@"
    fi
    kill -0 "$relay"
    sleep 1
done
exit 1
