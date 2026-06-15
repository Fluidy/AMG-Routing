"""Evaluation metric loggers."""

from __future__ import annotations

import os

import numpy as np

from amg_routing.metric_progress import print_metric_progress


class Logger:
    """Accumulate per-episode evaluation metrics in experiment npy files."""

    def __init__(self, name, results_dir, save_every_num, max_step, save_loss=False):
        self.save_loss = bool(save_loss)
        self.save_every_num = int(save_every_num)
        self.name = str(name)
        self.dir = str(results_dir)
        self.max_step = int(max_step)

        self.cum_e2e_delay = 0.0
        self.cum_elapsed_time = 0.0
        self.cum_return = 0.0
        self.throughput_total = 0.0
        self.cum_loss = 0.0
        self.step_cnt = 0
        self.episode_cnt = 0
        self.packet_loss_count = 0
        self.cum_packet_loss_rate = 0.0

        self.loss_list = []
        self.return_list = []
        self.packet_loss_list = []
        self.throughput_list = []
        self.loss_runs = []
        self.return_runs = []
        self.packet_loss_runs = []
        self.throughput_runs = []

    def add(self, completed_packet_e2e_delay, loss, t, k, epsilon, packet_loss_count, current_nodes, delivered_count, elapsed_time_step):
        self.cum_e2e_delay += float(completed_packet_e2e_delay)
        self.cum_elapsed_time += float(elapsed_time_step)
        self.cum_loss += float(loss)
        self.step_cnt += 1
        self.packet_loss_count += int(packet_loss_count)

        if t != self.max_step - 1 and len(current_nodes) != 0:
            return

        self.episode_cnt += 1
        self.cum_return += self.cum_e2e_delay
        throughput = float(delivered_count) * 10.0 / float(self.cum_elapsed_time) if self.cum_elapsed_time > 0 else 0.0
        packet_total = int(delivered_count) + int(self.packet_loss_count)
        packet_loss_rate = float(self.packet_loss_count) / float(packet_total) if packet_total > 0 else 0.0

        self.throughput_total += throughput
        self.cum_packet_loss_rate += packet_loss_rate
        self.throughput_list.append(throughput)
        self.packet_loss_list.append(packet_loss_rate)
        self.return_list.append(float(self.cum_e2e_delay) / float(delivered_count) if delivered_count > 0 else 0.0)

        average_loss = self.cum_loss / max(1, self.step_cnt)
        self.loss_list.append(average_loss)

        self.cum_e2e_delay = 0.0
        self.cum_elapsed_time = 0.0
        self.step_cnt = 0
        self.cum_loss = 0.0
        self.packet_loss_count = 0

        if self.episode_cnt % self.save_every_num == 0:
            average_return = self.cum_return / float(self.save_every_num) / float(delivered_count) if delivered_count > 0 else 0.0
            loss_rate = self.cum_packet_loss_rate / float(self.save_every_num)
            throughput_avg = self.throughput_total / float(self.save_every_num)
            self.cum_return = 0.0
            self.cum_packet_loss_rate = 0.0
            self.throughput_total = 0.0
            print_metric_progress(
                k,
                self.episode_cnt - self.save_every_num + 1,
                self.episode_cnt,
                self.name,
                epsilon,
                loss=average_loss,
                average_return=average_return,
                packet_loss_rate=loss_rate,
                throughput=throughput_avg,
            )
            self.save_run()

    def save_run(self):
        np.save(os.path.join(self.dir, "return_" + self.name), self.return_list)
        np.save(os.path.join(self.dir, "packet_loss_rate_" + self.name), self.packet_loss_list)
        np.save(os.path.join(self.dir, "throughput_" + self.name), self.throughput_list)
        if self.save_loss:
            np.save(os.path.join(self.dir, "loss_" + self.name), self.loss_list)

    def latest(self):
        """Return the most recent episode metrics using the rollout logger schema."""
        if not self.return_list:
            return {
                "delay": np.nan,
                "queue_delay": np.nan,
                "backoff_delay": np.nan,
                "link_delay": np.nan,
                "sync_delay": np.nan,
                "throughput": np.nan,
                "loss_rate": np.nan,
            }
        return {
            "delay": float(self.return_list[-1]),
            "queue_delay": np.nan,
            "backoff_delay": np.nan,
            "link_delay": np.nan,
            "sync_delay": np.nan,
            "throughput": float(self.throughput_list[-1]),
            "loss_rate": float(self.packet_loss_list[-1]),
        }

    def mc_summary(self):
        self.save_run()
        self.loss_runs.append(self.loss_list)
        self.return_runs.append(self.return_list)
        self.packet_loss_runs.append(self.packet_loss_list)
        self.throughput_runs.append(self.throughput_list)

        np.save(os.path.join(self.dir, "return_sum_" + self.name), np.asarray(self.return_runs, dtype=object))
        np.save(os.path.join(self.dir, "packet_loss_rate_sum_" + self.name), np.asarray(self.packet_loss_runs, dtype=object))
        np.save(os.path.join(self.dir, "throughput_sum_" + self.name), np.asarray(self.throughput_runs, dtype=object))
        if self.save_loss:
            np.save(os.path.join(self.dir, "loss_sum_" + self.name), np.asarray(self.loss_runs, dtype=object))

        self.loss_list = []
        self.return_list = []
        self.packet_loss_list = []
        self.throughput_list = []
        self.episode_cnt = 0

