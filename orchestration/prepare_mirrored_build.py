"""Generate a build-transport-only derivative; never edit the upstream Dockerfile."""
import difflib
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
source=(ROOT/'external/HyperAgents/Dockerfile').read_text()
prefix=('PIP_INDEX_URL=http://192.168.5.2:18882/pypi/simple '
        'PIP_TRUSTED_HOST=192.168.5.2 PIP_TIMEOUT=600 '
        'NO_PROXY=192.168.5.2 no_proxy=192.168.5.2 ')
modified=re.sub(r'^RUN pip install ', 'RUN '+prefix+'pip install ',source,flags=re.MULTILINE)
modified=modified.replace('--index-url https://download.pytorch.org/whl/cu130',
                          '--index-url http://192.168.5.2:18882/torch/whl/cu130')
destination=ROOT/'orchestration/Dockerfile.mirrored'
destination.write_text(modified)
diff=''.join(difflib.unified_diff(source.splitlines(True),modified.splitlines(True),
    fromfile='upstream/Dockerfile',tofile='transport/Dockerfile.mirrored'))
(ROOT/'artifacts/orchestration/build_transport.diff').write_text(diff)
(ROOT/'reports/evidence/build_transport.json').write_text(json.dumps({
    'upstream_dockerfile_sha256':hashlib.sha256(source.encode()).hexdigest(),
    'transport_dockerfile_sha256':hashlib.sha256(modified.encode()).hexdigest(),
    'changes':'Only pip index/download transport and timeout; all original installation operations and package constraints preserved'
},indent=2)+'\n')
print(destination)
