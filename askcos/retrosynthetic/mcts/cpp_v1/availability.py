from __future__ import annotations

import askcos.global_config as gc
from . import client


def client_online(c: client.Client) -> bool:
    try:
        resp = c.get_result_ids()
        if resp["status"] == "ok":
            return True
    except Exception:
        pass
    return False


# NOTE: Takes ~5s to return for the False case.
#       Do NOT call this on performance critical path.
def is_available() -> bool:
    """True if one of the servers is online"""
    for server_config in gc.CPP_Tree_Builder_v1_Config["servers"]:
        c = client.Client(**server_config)
        if client_online(c):
            return True
    return False
