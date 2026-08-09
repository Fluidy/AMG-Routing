"""Metric loggers used by training runs."""

from __future__ import annotations

import os

import numpy as np

from amg_routing.metric_progress import print_metric_progress


class Logger:
    """Accumulate per-episode training metrics and save per-run arrays."""

    def __init__(
        self,
        name,
        results_dir,
        save_every_num,
        max_step,
        save_loss=False,
        save_completion_metrics=False,
    ):
        self.packet_size = 2  # KB
        self.save_loss = bool(save_loss)
        self.save_every_num = int(save_every_num)
        self.name = str(name)
        self.dir = str(results_dir)
        self.max_step = int(max_step)
        self.save_completion_metrics = bool(save_completion_metrics)

        self.sum_queue_delay = 0.0
        self.sum_back_delay = 0.0
        self.sum_link_delay = 0.0
        self.cum_e2e_delay = 0.0
        self.cum_elapsed_time = 0.0
        self.cum_return = 0.0
        self.cum_loss = 0.0
        self.step_cnt = 0
        self.episode_cnt = 0
        self.packet_loss_count = 0
        self.cum_packet_loss_rate = 0.0
        self.throughput_total = 0.0

        self.average_queue_delay_list = []
        self.average_back_delay_list = []
        self.average_link_delay_list = []
        self.loss_list = []
        self.return_list = []
        self.packet_loss_list = []
        self.throughput_list = []
        self.admitted_count_list = []
        self.delivered_count_list = []
        self.unfinished_count_list = []
        self.completion_rate_list = []
        self.completed_packet_delay_ms_list = []
        self.deadline_capped_delay_ms_list = []

    def record_completion_metrics(self, metrics):
        """Append report-only unique-packet episode metrics."""
        if not self.save_completion_metrics:
            return
        self.admitted_count_list.append(int(metrics["admitted_count"]))
        self.delivered_count_list.append(int(metrics["delivered_count"]))
        self.unfinished_count_list.append(int(metrics["unfinished_count"]))
        self.completion_rate_list.append(float(metrics["completion_rate"]))
        self.completed_packet_delay_ms_list.append(
            float(metrics["completed_packet_delay_ms"])
        )
        self.deadline_capped_delay_ms_list.append(
            float(metrics["deadline_capped_delay_ms"])
        )

    def add(
        self,
        completed_packet_e2e_delay,
        loss,
        t,
        k,
        epsilon,
        packet_loss_count,
        current_nodes,
        delivered_count,
        elapsed_time_step,
        queue_delay_step,
        back_delay_step,
        link_delay_step,
        sync_delay_step=0.0,
    ):
        self.sum_queue_delay += float(queue_delay_step)
        self.sum_back_delay += float(back_delay_step)
        self.sum_link_delay += float(link_delay_step)
        self.cum_e2e_delay += float(completed_packet_e2e_delay)
        self.cum_elapsed_time += float(elapsed_time_step)
        self.cum_loss += float(loss)
        self.step_cnt += 1
        self.packet_loss_count += int(packet_loss_count)

        if t != self.max_step - 1 and len(current_nodes) != 0:
            return

        self.episode_cnt += 1
        self.cum_return += self.cum_e2e_delay
        throughput = 0.0 if self.cum_elapsed_time == 0 else float(delivered_count) * self.packet_size * 8.0 / self.cum_elapsed_time
        packet_total = int(delivered_count) + int(self.packet_loss_count)
        packet_loss_rate = 0.0 if packet_total == 0 else float(self.packet_loss_count) / float(packet_total)

        self.throughput_total += throughput
        self.cum_packet_loss_rate += packet_loss_rate
        self.throughput_list.append(throughput)
        self.packet_loss_list.append(packet_loss_rate)

        if delivered_count == 0:
            self.return_list.append(0.0)
            self.average_queue_delay_list.append(0.0)
            self.average_back_delay_list.append(0.0)
            self.average_link_delay_list.append(0.0)
        else:
            self.return_list.append(self.cum_e2e_delay / float(delivered_count))
            self.average_queue_delay_list.append(self.sum_queue_delay / float(delivered_count))
            self.average_back_delay_list.append(self.sum_back_delay / float(delivered_count))
            self.average_link_delay_list.append(self.sum_link_delay / float(delivered_count))

        average_loss = self.cum_loss / max(1, self.step_cnt)
        self.loss_list.append(average_loss)

        self.sum_queue_delay = 0.0
        self.sum_back_delay = 0.0
        self.sum_link_delay = 0.0
        self.cum_e2e_delay = 0.0
        self.cum_elapsed_time = 0.0
        self.step_cnt = 0
        self.cum_loss = 0.0
        self.packet_loss_count = 0

        if self.episode_cnt % self.save_every_num == 0:
            average_return = self.cum_return / float(self.save_every_num) / float(delivered_count) if delivered_count else 0.0
            loss_rate = self.cum_packet_loss_rate / float(self.save_every_num)
            throughput = self.throughput_total / float(self.save_every_num)
            print_metric_progress(
                k,
                self.episode_cnt - self.save_every_num + 1,
                self.episode_cnt,
                self.name,
                epsilon,
                loss=average_loss,
                average_return=average_return,
                packet_loss_rate=loss_rate,
                throughput=throughput,
            )
            self.cum_return = 0.0
            self.cum_packet_loss_rate = 0.0
            self.throughput_total = 0.0
            self.save_run(k)

    def save_run(self, k):
        """Persist the current run even when it has fewer than save_every_num episodes."""
        k_str = str(k)
        np.save(os.path.join(self.dir, "return", self.name + k_str + ".npy"), self.return_list)
        np.save(os.path.join(self.dir, "packet_loss_rate", self.name + k_str + ".npy"), self.packet_loss_list)
        np.save(os.path.join(self.dir, "throughput", self.name + k_str + ".npy"), self.throughput_list)
        np.save(os.path.join(self.dir, "average_queue_delay", self.name + k_str + ".npy"), self.average_queue_delay_list)
        np.save(os.path.join(self.dir, "average_back_delay", self.name + k_str + ".npy"), self.average_back_delay_list)
        np.save(os.path.join(self.dir, "average_link_delay", self.name + k_str + ".npy"), self.average_link_delay_list)
        if self.save_completion_metrics:
            np.save(os.path.join(self.dir, "admitted_count", self.name + k_str + ".npy"), self.admitted_count_list)
            np.save(os.path.join(self.dir, "delivered_count", self.name + k_str + ".npy"), self.delivered_count_list)
            np.save(os.path.join(self.dir, "unfinished_count", self.name + k_str + ".npy"), self.unfinished_count_list)
            np.save(os.path.join(self.dir, "completion_rate", self.name + k_str + ".npy"), self.completion_rate_list)
            np.save(
                os.path.join(self.dir, "completed_packet_delay_ms", self.name + k_str + ".npy"),
                self.completed_packet_delay_ms_list,
            )
            np.save(
                os.path.join(self.dir, "deadline_capped_delay_ms", self.name + k_str + ".npy"),
                self.deadline_capped_delay_ms_list,
            )
        if self.save_loss:
            np.save(os.path.join(self.dir, "loss", self.name + k_str + ".npy"), self.loss_list)

    def mc_summary(self):
        """Compatibility summary writer for callers that expect aggregate arrays."""
        np.save(os.path.join(self.dir, "return_sum_" + self.name), np.asarray([self.return_list], dtype=object))
        np.save(os.path.join(self.dir, "packet_loss_rate_sum_" + self.name), np.asarray([self.packet_loss_list], dtype=object))
        np.save(os.path.join(self.dir, "throughput_sum_" + self.name), np.asarray([self.throughput_list], dtype=object))

