"""Carry the Agent's HTTP proxy stream across the isolated Unix socket."""

import asyncio
import sys
from pathlib import Path

SOCKET = Path("/run/opb-egress/proxy.sock")


async def pipe(reader, writer):
    while data := await reader.read(65536):
        writer.write(data)
        await writer.drain()
    if writer.can_write_eof():
        writer.write_eof()


async def forward(reader, writer, connect):
    upstream_writer = None
    tasks = ()
    try:
        upstream_reader, upstream_writer = await connect()
        tasks = (
            asyncio.create_task(pipe(reader, upstream_writer)),
            asyncio.create_task(pipe(upstream_reader, writer)),
        )
        await asyncio.gather(*tasks)
    except OSError:
        pass
    finally:
        for task in tasks:
            task.cancel()
        writer.close()
        if upstream_writer is not None:
            upstream_writer.close()


async def main(sidecar):
    if sidecar:
        SOCKET.unlink(missing_ok=True)
        listener = await asyncio.start_unix_server(
            lambda r, w: forward(
                r, w, lambda: asyncio.open_connection("127.0.0.1", 3128)
            ),
            SOCKET,
        )
        SOCKET.chmod(0o666)
    else:
        listener = await asyncio.start_server(
            lambda r, w: forward(r, w, lambda: asyncio.open_unix_connection(SOCKET)),
            "127.0.0.1",
            3128,
        )
    async with listener:
        await listener.serve_forever()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] == ["sidecar"]))
