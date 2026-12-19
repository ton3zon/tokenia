"""Which account on this machine a local connection comes from (Linux: /proc/net/tcp, tcp6).

Callers on this machine need no API key, but only when they run as the same account as Tokenia:
another account could otherwise run agents as Tokenia's user."""

from __future__ import annotations

import ipaddress
import struct
from pathlib import Path

TABLES = {4: Path("/proc/net/tcp"), 6: Path("/proc/net/tcp6")}


def _hex(address: ipaddress.IPv4Address | ipaddress.IPv6Address, port: int) -> str:
    """An address as /proc/net/tcp writes it: 32-bit words in this machine's byte order, then the port."""
    packed = address.packed
    words = "".join("%08X" % struct.unpack("=I", packed[i:i + 4])[0] for i in range(0, len(packed), 4))
    return f"{words}:{port:04X}"


def owner(client: tuple[str, int] | None, server: tuple[str, int] | None) -> int | None:
    """The uid of the socket a connection comes from, if that socket is on this machine; else None."""
    if not client or not server:
        return None
    try:
        ends = [ipaddress.ip_address(client[0]), ipaddress.ip_address(server[0])]
    except ValueError:
        return None
    candidates = []
    for version in (4, 6):  # an IPv4 caller of a server on "::" shows as ::ffff:a.b.c.d on one side only
        forms = []
        for end in ends:
            mapped = end.ipv4_mapped if end.version == 6 else None
            if version == 4:
                forms.append(end if end.version == 4 else mapped)
            else:
                forms.append(end if end.version == 6 else ipaddress.IPv6Address(f"::ffff:{end}"))
        if None not in forms:
            candidates.append((version, _hex(forms[0], client[1]), _hex(forms[1], server[1])))
    for version, local, remote in candidates:
        try:
            lines = TABLES[version].read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            fields = line.split()
            if len(fields) > 7 and fields[1] == local and fields[2] == remote:
                return int(fields[7])
    return None
