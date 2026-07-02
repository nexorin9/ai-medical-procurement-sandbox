"""ai-medical-procurement-sandbox · pytest 入口

按模块拆分的测试文件命名约定：
- test_adapter.py       · 适配层
- test_datasets.py      · 测试集
- test_adversarial.py   · 对抗扰动
- test_adversarial_benchmark.py · 对抗可复现 benchmark
- test_bias.py          · 偏见切片
- test_bias_runner.py   · 偏见端到端
- test_probe.py         · 探针
- test_scoring_edges.py · 评分边界
- test_scoring_explainer.py · 归因
- test_baseline_compare.py · baseline diff
- test_benchmark_repro.py · 可复现 benchmark
- test_horizontal_compare.py · 多模型横向
- test_scoring_pipeline.py · 评分端到端
- test_nmpa_mapper.py   · NMPA 字段映射
- test_pdf_renderer.py  · PDF
- test_docx_renderer.py · docx
- test_json_exporter.py · JSON + 审计 log
- test_fix_suggester.py · 修复建议
- test_report_pipeline.py · 报告端到端
- test_compare.py       · 版本 diff
- test_compare_render.py · 差异渲染
- test_api.py           · FastAPI 路由
- test_cli.py           · Typer CLI
"""
