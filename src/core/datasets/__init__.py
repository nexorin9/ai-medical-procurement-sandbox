"""datasets · 多模态测试集工厂

合成 / 抽样三类数据：
- 影像（NIH ChestX-ray14 / MedNIST 子集脱敏回退）
- 文本（医嘱 / 病程 / 检验报告模板生成）
- 时序（ICU 关键生命体征事件流）

**统一入口** ：:func:`unified_loader`（推荐），按模态分发到子生成器；
高级需求也可直接调用各模态的 ``load_imaging_subset`` /
``generate_text_subset`` / ``generate_timeseries_subset``。
"""
from .factory import Dataset, unified_loader
from .imaging import (
    AGE_GROUPS,
    COMORBIDITY_CLUSTERS,
    DEFAULT_IMAGING_SIZE,
    IMAGING_LABELS,
    NIH_SUBSET_PATH_ENV,
    SEX_VALUES,
    load_imaging_subset,
)
from .schemas import (
    ImagingSample,
    Modality,
    Sample,
    SensitiveAttr,
    TextSample,
    TimeseriesSample,
)
from .text import VariablePool, generate_text_subset
from .timeseries import TimeseriesAnomalyRecord, generate_timeseries_subset

__all__ = [
    # 主要入口
    "Dataset",
    "unified_loader",
    # 共享 schema
    "Modality",
    "Sample",
    "SensitiveAttr",
    "ImagingSample",
    "TextSample",
    "TimeseriesSample",
    # imaging
    "load_imaging_subset",
    "DEFAULT_IMAGING_SIZE",
    "IMAGING_LABELS",
    "AGE_GROUPS",
    "SEX_VALUES",
    "COMORBIDITY_CLUSTERS",
    "NIH_SUBSET_PATH_ENV",
    # text
    "VariablePool",
    "generate_text_subset",
    # timeseries
    "TimeseriesAnomalyRecord",
    "generate_timeseries_subset",
]
