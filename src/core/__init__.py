"""ai-medical-procurement-sandbox · 核心评估引擎

按业务子系统拆分子包：adapter / datasets / adversarial / bias / probe / scoring / report / compare / api / cli。
每个子包独立可测，跨子包仅通过 ``__init__`` 暴露的统一接口调用。
"""

__version__ = "0.1.0"
__all__ = [
    "adapter",
    "datasets",
    "adversarial",
    "bias",
    "probe",
    "scoring",
    "report",
    "compare",
    "api",
    "cli",
]
