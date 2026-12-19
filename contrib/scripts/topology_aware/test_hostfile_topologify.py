#!/usr/bin/env python3
#
# Copyright (c) 2026      Amazon.com, Inc. or its affiliates. All rights reserved.
#

import importlib.util
import io
from pathlib import Path
import unittest
from unittest import mock


SCRIPT_PATH = Path(__file__).with_name("hostfile-topologify.py")
SPEC = importlib.util.spec_from_file_location("hostfile_topologify", SCRIPT_PATH)
hostfile_topologify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hostfile_topologify)


class FakeEC2Client:
    def __init__(self, instances, topology):
        self.instances = instances
        self.topology = topology
        self.topology_calls = []

    def describe_instances(self, Filters, MaxResults, NextToken):
        requested_ips = set(Filters[0]["Values"])
        matching_instances = []
        for instance in self.instances:
            interface_ips = {
                interface.get("PrivateIpAddress")
                for interface in instance["NetworkInterfaces"]
            }
            if requested_ips.intersection(interface_ips):
                matching_instances.append(instance)

        return {"Reservations": [{"Instances": matching_instances}]}

    def describe_instance_topology(self, InstanceIds, NextToken):
        self.topology_calls.append(list(InstanceIds))
        return {
            "Instances": [
                {
                    "InstanceId": instance_id,
                    "NetworkNodes": self.topology[instance_id],
                }
                for instance_id in InstanceIds
                if instance_id in self.topology
            ]
        }


class HostfileTopologifyTests(unittest.TestCase):
    def run_topologify(self, hostnames, topology_by_hostname,
                       network_interfaces_by_hostname=None):
        network_interfaces_by_hostname = network_interfaces_by_hostname or {}
        unique_hostnames = list(dict.fromkeys(hostnames))
        hostname_to_ip = {
            hostname: "192.0.2.%d" % (index + 1)
            for index, hostname in enumerate(unique_hostnames)
        }
        instances = []
        topology = {}

        for index, hostname in enumerate(unique_hostnames):
            instance_id = "i-%04d" % index
            interfaces = network_interfaces_by_hostname.get(
                hostname,
                [{"PrivateIpAddress": hostname_to_ip[hostname]}]
            )
            instances.append({
                "InstanceId": instance_id,
                "NetworkInterfaces": interfaces,
            })
            if hostname in topology_by_hostname:
                topology[instance_id] = topology_by_hostname[hostname]

        client = FakeEC2Client(instances, topology)
        input_file = io.StringIO("".join("%s\n" % hostname for hostname in hostnames))
        output_file = io.StringIO()

        with mock.patch.object(
                hostfile_topologify.boto3, "client", return_value=client), \
                mock.patch.object(
                    hostfile_topologify.socket,
                    "getfqdn",
                    side_effect=lambda value: value), \
                mock.patch.object(
                    hostfile_topologify.socket,
                    "gethostbyname",
                    side_effect=hostname_to_ip.__getitem__), \
                mock.patch.object(hostfile_topologify.time, "sleep"):
            hostfile_topologify.generate_topology_csv(input_file, output_file)

        return output_file.getvalue().splitlines(), client

    def test_orders_three_level_hierarchy_and_keeps_parent_groups_adjacent(self):
        hostnames = ["host-c", "host-b", "host-a", "host-d"]
        topology = {
            "host-a": ("level-0", "parent-a", "child-a"),
            "host-b": ("level-0", "parent-a", "child-b"),
            "host-c": ("level-0", "parent-b", "child-a"),
            "host-d": ("level-1", "parent-a", "child-a"),
        }

        output, _ = self.run_topologify(hostnames, topology)

        self.assertEqual(["host-a", "host-b", "host-c", "host-d"], output)
        self.assertCountEqual(hostnames, output)

    def test_uses_fourth_level_when_earlier_levels_are_identical(self):
        hostnames = ["host-b", "host-a"]
        topology = {
            "host-a": ("level-0", "level-1", "level-2", "level-3-a"),
            "host-b": ("level-0", "level-1", "level-2", "level-3-b"),
        }

        output, _ = self.run_topologify(hostnames, topology)

        self.assertEqual(["host-a", "host-b"], output)

    def test_preserves_input_order_for_identical_paths(self):
        hostnames = ["host-c", "host-a", "host-b"]
        topology = {
            hostname: ("level-0", "level-1", "level-2")
            for hostname in hostnames
        }

        output, _ = self.run_topologify(hostnames, topology)

        self.assertEqual(hostnames, output)

    def test_output_is_full_path_order_for_input_permutations(self):
        topology = {
            "host-a": ("level-0", "parent-a", "child-b"),
            "host-b": ("level-0", "parent-a", "child-a"),
            "host-c": ("level-0", "parent-b", "child-a"),
        }
        expected = ["host-b", "host-a", "host-c"]

        for hostnames in (["host-a", "host-b", "host-c"],
                          ["host-c", "host-a", "host-b"]):
            with self.subTest(hostnames=hostnames):
                output, _ = self.run_topologify(hostnames, topology)
                self.assertEqual(expected, output)
                self.assertCountEqual(hostnames, output)

    def test_sorts_once_across_input_batch_boundary(self):
        hostnames = ["host-%02d" % index for index in range(66)]
        topology = {
            hostname: ("level-0", "parent-b", "child-%02d" % index)
            for index, hostname in enumerate(hostnames[:64])
        }
        topology.update({
            hostname: ("level-0", "parent-a", "child-%02d" % index)
            for index, hostname in enumerate(hostnames[64:])
        })

        output, client = self.run_topologify(hostnames, topology)

        self.assertEqual(hostnames[64:], output[:2])
        self.assertEqual(2, len(client.topology_calls))
        self.assertCountEqual(hostnames, output)

    def test_accepts_variable_depth_paths(self):
        hostnames = ["host-b", "host-a", "host-c"]
        topology = {
            "host-a": ("level-0", "level-1", "level-2"),
            "host-b": ("level-0", "level-1", "level-2", "level-3"),
            "host-c": ("level-1", "level-1", "level-2"),
        }

        output, _ = self.run_topologify(hostnames, topology)

        self.assertEqual(["host-a", "host-b", "host-c"], output)

    def test_preserves_repeated_hostnames_for_oversubscription(self):
        hostnames = ["host-b", "host-a", "host-a"]
        topology = {
            "host-a": ("level-0", "parent-a", "child-a"),
            "host-b": ("level-0", "parent-b", "child-a"),
        }

        output, _ = self.run_topologify(hostnames, topology)

        self.assertEqual(["host-a", "host-a", "host-b"], output)
        self.assertCountEqual(hostnames, output)

    def test_ignores_interface_without_private_ip_address(self):
        hostnames = ["host-a"]
        topology = {"host-a": ("level-0", "level-1", "level-2")}
        interfaces = {
            "host-a": [
                {"InterfaceType": "efa-only"},
                {"PrivateIpAddress": "192.0.2.1"},
            ]
        }

        output, _ = self.run_topologify(hostnames, topology, interfaces)

        self.assertEqual(hostnames, output)

if __name__ == "__main__":
    unittest.main()
