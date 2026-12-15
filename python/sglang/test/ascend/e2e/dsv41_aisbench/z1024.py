import os

# Dev original (AkiYangDev/sglang issue #15 re-test package) with the hard-coded
# /a3 paths and 127.0.0.1:30000 replaced by env vars; the defaults are the dev values.
WORK_DIR = os.environ.get("DSV41_WORK_DIR", "/a3")
HOST_IP = os.environ.get("DSV41_HOST", "127.0.0.1")
HOST_PORT = os.environ.get("DSV41_PORT", "30000")

datasets = [
    dict(
        abbr="128k1k-fixed-ids",
        infer_cfg=dict(
            inferencer=dict(
                type="ais_bench.benchmark.openicl.icl_inferencer.GenInferencer"
            ),
            prompt_template=dict(
                template="{question}",
                type="ais_bench.benchmark.openicl.icl_prompt_template.PromptTemplate",
            ),
            retriever=dict(
                type="ais_bench.benchmark.openicl.icl_retriever.ZeroRetriever"
            ),
        ),
        path=f"{WORK_DIR}/ais_samples.jsonl",
        reader_cfg=dict(
            input_columns=[
                "question",
                "max_out_len",
            ],
            output_column="answer",
        ),
        type="ais_bench.benchmark.datasets.CustomDataset",
    ),
]
models = [
    dict(
        abbr="dsv41-a3",
        api_key="",
        attr="service",
        batch_size=1024,
        generation_kwargs=dict(
            prompt=__import__("json").loads(open(f"{WORK_DIR}/prompt.ids.json").read()),
            ignore_eos=True,
            return_cached_tokens_details=True,
            return_spec_tokens_details=True,
            temperature=0,
        ),
        host_ip=HOST_IP,
        host_port=int(HOST_PORT),
        max_out_len=1024,
        model="dsv4",
        path=f"{WORK_DIR}/tokenizer",
        request_rate=0,
        retry=1,
        stream=True,
        trust_remote_code=False,
        type="ais_bench.benchmark.models.api_models.vllm_custom_api.VLLMCustomAPI",
        url="",
        use_timestamp=False,
    ),
]
summarizer = dict(
    attr="performance",
    calculator=dict(
        stats_list=[
            "Average",
            "Min",
            "Max",
            "Median",
            "P75",
            "P90",
            "P95",
            "P99",
        ],
        type="ais_bench.benchmark.calculators.DefaultPerfMetricCalculator",
    ),
    type="ais_bench.benchmark.summarizers.DefaultPerfSummarizer",
)
