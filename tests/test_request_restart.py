"""Restart accounting at real batch boundaries, without a latency predictor."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from vidur.config import (
    MetricsConfig,
    SarathiSchedulerConfig,
    SimulationConfig,
    VllmSchedulerConfig,
)
from vidur.entities import Batch, Replica, Request
from vidur.metrics import MetricsStore
from vidur.metrics.constants import (
    RequestMetricsTimeDistributions,
    TokenCompletionMetricsTimeSeries,
    TokenMetricsTimeDistribution,
)
from vidur.scheduler.replica_scheduler.sarathi_replica_scheduler import (
    SarathiReplicaScheduler,
)
from vidur.scheduler.replica_scheduler.vllm_replica_scheduler import (
    VLLMReplicaScheduler,
)


class RequestRestartTest(unittest.TestCase):
    def setUp(self):
        output = TemporaryDirectory()
        self.addCleanup(output.cleanup)
        self.config = SimulationConfig(
            metrics_config=MetricsConfig(
                output_dir=output.name,
                store_token_completion_metrics=True,
                store_utilization_metrics=False,
                store_batch_metrics=False,
            )
        )
        self.metrics = MetricsStore(self.config)
        sketch = self.metrics._token_metrics_time_distribution[
            TokenMetricsTimeDistribution.DECODE_TOKEN_EXECUTION_PLUS_PREMPTION_TIME
        ]
        # Observe exact intervals before DDSketch quantizes them.
        self.record_itl = Mock(wraps=sketch.put)
        sketch.put = self.record_itl

    def finish(self, request, time, tokens):
        batch = Batch(0, [request], [tokens])
        batch.on_schedule(time - 1)
        batch.on_batch_end(time)
        self.metrics.on_batch_end(time, batch, 0, 0)

    def check_outputs(self, *expected):
        ttft = self.metrics._request_metrics_time_distributions[
            RequestMetricsTimeDistributions.PREFILL_TIME_E2E
        ]
        prefills, decodes, intervals = [], [], []
        for request, prompt, times in expected:
            self.assertTrue(request.completed)
            self.assertEqual(request.num_processed_tokens, prompt + len(times))
            self.assertEqual(request.completed_at, times[-1])
            self.assertEqual(request.prefill_completed_at, times[0])
            self.assertEqual(
                dict(ttft._data_series)[request.id], times[0] - request.arrived_at
            )
            prefills.append((times[0], prompt))
            decodes.extend((t, 1) for t in times[1:])
            intervals.extend(b - a for a, b in zip(times, times[1:]))

        series = self.metrics._token_completion_metrics_time_series
        self.assertCountEqual(
            [call.args[0] for call in self.record_itl.call_args_list], intervals
        )
        self.assertCountEqual(
            series[TokenCompletionMetricsTimeSeries.PREFILL_COMPLETIONS]._data_series,
            prefills,
        )
        self.assertCountEqual(
            series[TokenCompletionMetricsTimeSeries.DECODE_COMPLETIONS]._data_series,
            decodes,
        )

    def test_partial_prefill_and_single_output(self):
        request = Request(1, 5, 1)
        self.finish(request, 3, 2)
        request.restart()
        self.assertEqual(request.size, (5, 1))
        self.finish(request, 6, 2)
        self.finish(request, 8, 3)
        self.check_outputs((request, 5, [8]))

    def test_decode_restart_counts_the_entire_gap(self):
        request = Request(1, 5, 4)
        self.finish(request, 2, 5)
        self.finish(request, 3, 1)
        request.restart()
        self.assertEqual(request.size, (7, 2))
        self.finish(request, 9, 4)
        self.finish(request, 15, 3)
        self.finish(request, 17, 1)
        self.check_outputs((request, 5, [2, 3, 15, 17]))

    def test_first_output_outside_metric_window(self):
        request = Request(0, 3, 2)
        self.config.metrics_config.min_batch_index = Batch._id + 2
        self.finish(request, 1, 3)
        request.restart()
        self.finish(request, 6, 2)
        self.finish(request, 9, 2)
        self.record_itl.assert_called_once_with(8)
        self.assertEqual(request.prefill_completed_at, 1)

    def test_restart_during_recomputation(self):
        request = Request(1, 5, 3)
        self.finish(request, 2, 5)
        request.restart()
        self.finish(request, 5, 2)
        request.restart()
        self.assertEqual(request.size, (6, 2))
        self.finish(request, 9, 6)
        request.restart()
        self.assertEqual(request.size, (7, 1))
        self.finish(request, 10, 3)
        self.finish(request, 20, 4)
        self.check_outputs((request, 5, [2, 9, 20]))

    def run_at_capacity(self, scheduler_cls, schedule, *requests):
        rc = self.config.cluster_config.replica_config
        generator = self.config.request_generator_config
        scheduler = scheduler_cls(
            rc, schedule, generator, Replica(rc, generator), 1, None
        )
        for request in requests:
            scheduler.add_request(request)
        outputs = {r.id: [] for r in requests}
        peak = 0
        for time in range(1, 10):
            if scheduler.is_empty():
                break
            (batch,) = scheduler.on_schedule()
            peak = max(peak, scheduler.num_allocated_blocks)
            batch.on_schedule(time - 1)
            batch.on_batch_end(time)
            scheduler.on_batch_end(batch)
            self.metrics.on_batch_end(time, batch, 0, scheduler.memory_usage_percent)
            for request in batch.requests:
                if request.is_prefill_complete:
                    outputs[request.id].append(time)

        self.assertEqual(peak, schedule.num_blocks)
        self.assertTrue(scheduler.is_empty())
        self.assertEqual(scheduler.num_allocated_blocks, 0)
        return [outputs[r.id] for r in requests]

    def test_eviction_during_chunked_prefill(self):
        schedule = SarathiSchedulerConfig(
            block_size=4, num_blocks=2, chunk_size=4, batch_size_cap=2
        )
        first, second = Request(0, 3, 3), Request(0, 4, 2)
        times = self.run_at_capacity(SarathiReplicaScheduler, schedule, first, second)
        self.assertEqual(second.num_restarts, 2)
        self.assertEqual(times, [[1, 2, 3], [4, 5]])
        self.check_outputs((first, 3, times[0]), (second, 4, times[1]))

    def test_repeated_eviction_during_interleaved_decode(self):
        schedule = VllmSchedulerConfig(block_size=4, num_blocks=2, batch_size_cap=2)
        first, second = Request(0, 2, 4), Request(0, 2, 4)
        times = self.run_at_capacity(VLLMReplicaScheduler, schedule, first, second)
        self.assertEqual(second.num_restarts, 3)
        self.assertEqual(times, [[1, 2, 4, 6], [1, 3, 5, 7]])
        self.check_outputs((first, 2, times[0]), (second, 2, times[1]))
