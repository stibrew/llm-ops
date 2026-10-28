#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Print a provenance record for an imported image: registry digest of the tag, file size, time.
image_digest.py docker.io prom/prometheus v3.15.0 store/images/prometheus.sqsh
"""

import json
import os
import sys
import time
import urllib.request

registry, repo, tag, sqsh = sys.argv[1:5]
ACCEPT = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)

if registry == "docker.io":
    tok_url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
    api = "https://registry-1.docker.io"
else:
    tok_url = f"https://{registry}/proxy_auth?scope=repository:{repo}:pull"
    api = f"https://{registry}"
token = json.load(urllib.request.urlopen(tok_url, timeout=30))["token"]
req = urllib.request.Request(
    f"{api}/v2/{repo}/manifests/{tag}", method="HEAD", headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT}
)
digest = urllib.request.urlopen(req, timeout=30).headers["Docker-Content-Digest"]
print(
    json.dumps(
        {
            "ref": f"{registry}/{repo}:{tag}",
            "digest": digest,
            "sqsh": sqsh,
            "sqsh_bytes": os.path.getsize(sqsh),
            "sqsh_mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(sqsh))),
            "resolved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        indent=1,
    )
)
