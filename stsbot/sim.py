"""sts_lightspeed Python modülünü yükler. Modül her makinede AYRI derlenir (platforma özgü).
Varsayılan yer: <repo>/sts_lightspeed/build. Başka yerdeyse: STS_BUILD_DIR ortam değişkeni.
"""
import os
import sys

from stsbot.config import ROOT

_BUILD = os.environ.get("STS_BUILD_DIR", os.path.join(ROOT, "sts_lightspeed", "build"))
if _BUILD not in sys.path:
    sys.path.insert(0, _BUILD)

try:
    import slaythespire as sts  # noqa: F401
except ImportError as e:  # pragma: no cover
    raise ImportError(
        f"slaythespire modülü bulunamadı ({_BUILD}). sts_lightspeed'i derlediniz mi? "
        "README > Kurulum > 3. adım."
    ) from e
