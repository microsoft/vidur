from types import SimpleNamespace

import pytest

from vidur.config_optimizer.config_explorer.capacity_search import CapacitySearch


@pytest.mark.parametrize(
    "queue, prefill, limit, expected",
    [
        (0.4, 0.8, None, True),
        (0.4, 0.8, 0.7, False),
        (0.4, 0.8, 0.8, True),
        (0.6, 0.8, 1.0, False),
        (0.4, 0.8, 0.9, True),
    ],
)
def test_prefill_constraint(tmp_path, queue, prefill, limit, expected):
    args = SimpleNamespace(
        scheduling_delay_slo_quantile=0.5,
        scheduling_delay_slo_value=0.5,
        prefill_e2e_slo_value=limit,
    )
    config = SimpleNamespace(to_human_readable_name=lambda: "test")
    plot = tmp_path / "plots" / "request_scheduling_delay.csv"
    plot.parent.mkdir()
    plot.write_text(f"request_scheduling_delay\n0\n{2 * queue}\n")
    if limit is not None:
        (tmp_path / "request_metrics.csv").write_text(
            f"request_scheduling_delay,prefill_e2e_time\n0,0\n{2 * queue},{2 * prefill}\n"
        )
    search = CapacitySearch(None, args)
    assert search._is_under_sla(
        str(plot if limit is None else tmp_path / "request_metrics.csv"), config
    ) == (expected, queue)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_invalid_prefill_limit(monkeypatch, value):
    from vidur.config_optimizer.config_explorer.main import get_args

    monkeypatch.setattr(
        "sys.argv",
        [
            "search",
            "--output-dir",
            ".",
            "--config-path",
            "a.yml",
            "--prefill-e2e-slo-value",
            value,
        ],
    )
    with pytest.raises(SystemExit) as err:
        get_args()
    assert err.value.code == 2


def test_cached_run_rechecks_prefill(tmp_path):
    args = SimpleNamespace(
        scheduling_delay_slo_quantile=0.99,
        scheduling_delay_slo_value=0.5,
        prefill_e2e_slo_value=None,
        cache_dir=str(tmp_path),
        output_dir=str(tmp_path),
        time_limit=30,
    )
    job = SimpleNamespace(
        get_hash=lambda: "example", get_human_readable_name=lambda: "run"
    )
    path = tmp_path / "runs" / "example" / "2.0" / "timestamp"
    (path / "plots").mkdir(parents=True)
    (path / "plots" / "request_scheduling_delay.csv").write_text(
        "request_scheduling_delay\n0.4\n"
    )
    metrics = path / "request_metrics.csv"
    metrics.write_text("request_scheduling_delay,prefill_e2e_time\n0.41,0.61\n")
    search = CapacitySearch(job, args)
    assert search.is_under_sla(2.0) == (True, 0.4)
    args.prefill_e2e_slo_value = 0.5
    assert search.is_under_sla(2.0) == (False, 0.41)
    metrics.write_text("request_scheduling_delay,prefill_e2e_time\n0.41,NaN\n")
    with pytest.raises(ValueError, match="Missing request"):
        search.is_under_sla(2.0)
