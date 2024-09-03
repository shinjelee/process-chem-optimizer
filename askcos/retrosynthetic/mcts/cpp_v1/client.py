from __future__ import annotations

import requests


class Client:
    def __init__(
        self,
        token: str = "userauthtoken",
        server: str = "https://localhost",
        admin_token: str = "admin_auth_token",
    ):
        self.token = token
        self.admin_token = admin_token
        self.server = server

        self.session = requests.Session()
        self.session.verify = False

    def set_token(self, token: str) -> None:
        self.token = token

    def set_admin_token(self, admin_token: str) -> None:
        self.admin_token = admin_token

    def _http_request(
        self, endpoint: str, data: dict = None, method: str = "GET", auth: str = "user"
    ) -> dict:
        url = self.server + endpoint

        headers = {}
        if auth == "user":
            headers["AuthToken"] = self.token
        elif auth == "admin":
            headers["AuthToken"] = self.admin_token
        else:
            raise RuntimeError("Unknown auth role: " + auth)

        resp = self.session.request(
            method, url, json=data, headers=headers, allow_redirects=True, timeout=10
        )
        # failed response does not guarantee to set status to non-ok
        if resp.status_code == requests.codes.ok:
            return resp.json()
        elif resp.status_code == requests.codes.bad_request:
            try:
                r = resp.json()
                if "status" in r:
                    return r
            except Exception:
                pass
        # likely network issues
        print("status: ", resp.status_code, ", error: ", resp.reason)
        return {"status": "failed", "msg": resp.reason}

    # user APIs
    def submit(
        self,
        smiles: str,
        time_limit: int = 0,
        visit_limit: int = 0,
        policies: dict = None,
        **kwargs,
    ) -> dict:
        data = {
            "smiles": smiles,
            "time_limit": int(time_limit),
            "visit_limit": int(visit_limit),
        }
        if policies is not None:
            data.update(policies)
        data.update(kwargs)
        return self._http_request(
            "/api/v1/TreeBuilder/submit", data=data, method="POST", auth="user"
        )

    def get_result_ids(self) -> dict:
        return self._http_request(
            "/api/v1/TreeBuilder/getresultids", data=None, method="GET", auth="user"
        )

    def get_results(self, jobids: list[int], erase: bool = True) -> dict:
        data = {"jobids": jobids}
        res = self._http_request(
            "/api/v1/TreeBuilder/getresults", data=data, method="POST", auth="user"
        )
        if erase and res["status"] == "ok" and res["results"] is not None:
            erase_jobids = []
            for r in res["results"]:
                erase_jobids.append(r["jobid"])
            erase_res = self.erase_results(jobids=erase_jobids)
            if erase_res["status"] != "ok":
                print("erase failed: ", erase_res)
        return res

    def erase_results(self, jobids: list[int]) -> dict:
        data = {"jobids": jobids}
        return self._http_request(
            "/api/v1/TreeBuilder/eraseresults", data=data, method="POST", auth="user"
        )

    # admin APIs
    def get_all_usertokens(self) -> dict:
        return self._http_request(
            "/api/v1/Admin/getallusertokens", data=None, method="GET", auth="admin"
        )

    def add_tokens(self, tokens: list[str]) -> dict:
        data = {"tokens": tokens}
        return self._http_request(
            "/api/v1/Admin/addtokens", data=data, method="POST", auth="admin"
        )

    def del_tokens(self, tokens: list[str]) -> dict:
        data = {"tokens": tokens}
        return self._http_request(
            "/api/v1/Admin/deltokens", data=data, method="POST", auth="admin"
        )

    def set_default_policy(self, policies: dict) -> dict:
        return self._http_request(
            "/api/v1/Admin/setdefaultpolicy", data=policies, method="POST", auth="admin"
        )


if __name__ == "__main__":
    import time

    c = Client()
    res = c.submit(
        smiles="OC[C@@H](O1)[C@@H](O)[C@@H](O)[C@@H]1N2N=C(C(N)=O)N=C2", time_limit=1
    )
    print(res)
    time.sleep(2.0)
    assert res["status"] == "ok"
    jobid = res["jobid"]
    print(c.get_result_ids())
    res = None
    while res is None:
        res = c.get_results(jobids=[jobid])
        if res["results"] is None:
            res = None
            time.sleep(1.0)
    print(res)
    assert res["no_results"] is None
    print("time_used (sec): ", res["results"][0]["time_used"])
    print("num_visits: ", res["results"][0]["num_visits"])
    print("num nodes: ", len(res["results"][0]["results"]["nodes"]))

    policies = {
        "selection_policy": {
            "type": "SelectionPolicy_UCB",
            "is_random": True,
            "uniform_dist_coef": 0.2,
        }
    }
    res = c.submit(
        smiles="OC[C@@H](O1)[C@@H](O)[C@@H](O)[C@@H]1N2N=C(C(N)=O)N=C2",
        time_limit=1,
        policies=policies,
    )
    print(res)
    time.sleep(2.0)
    assert res["status"] == "ok"
    jobid = res["jobid"]
    res = None
    res = c.get_results(jobids=[jobid])
    assert res["no_results"] is None
    print("time_used (sec): ", res["results"][0]["time_used"])
    print("num_visits: ", res["results"][0]["num_visits"])
    print("num nodes: ", len(res["results"][0]["results"]["nodes"]))

    res["results"][0]["results"] = None
    print("config: ", res["results"][0])

    # policies = {"expansion_policy":{"type":"TemplateCached","fastfilter_dir":"../../makeit-data/models/fast_filter/1","templaterelevance_model_dir":"../../makeit-data/models/template_prioritization/reaxys/1","template_json":"../../makeit-data/templates/retro.templates.json"},"selection_policy":{"type":"UCB"},"valuation_policy":{"type":"ValuationPolicy_MolSize","scale":0.1},"property_policy":{"type":"Buyable","size":10,"model_fn":"../../makeit-data/buyables/buyables.json"},"backpropagation_policy":{"type":"MinDepth","backtrack_penalty_action_score":1.0,"set_action_score_as_buyable_depth":True}}
    # c.set_default_policy(policies=policies)
