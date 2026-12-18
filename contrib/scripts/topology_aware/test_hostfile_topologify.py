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
    def describe_instances(self, Filters, MaxResults, NextToken):
        return {
            "Reservations": [{
                "Instances": [{
                    "InstanceId": "i-0000",
                    "NetworkInterfaces": [
                        {"InterfaceType": "efa-only"},
                        {"PrivateIpAddress": "192.0.2.1"},
                    ],
                }]
            }]
        }

    def describe_instance_topology(self, InstanceIds, NextToken):
        return {
            "Instances": [{
                "InstanceId": "i-0000",
                "NetworkNodes": ["level-0", "level-1", "level-2"],
            }]
        }


class HostfileTopologifyTests(unittest.TestCase):
    def test_ignores_interface_without_private_ip_address(self):
        input_file = io.StringIO("host-a\n")
        output_file = io.StringIO()

        with mock.patch.object(
                hostfile_topologify.boto3, "client", return_value=FakeEC2Client()), \
                mock.patch.object(
                    hostfile_topologify.socket, "getfqdn", return_value="host-a"), \
                mock.patch.object(
                    hostfile_topologify.socket, "gethostbyname", return_value="192.0.2.1"):
            hostfile_topologify.generate_topology_csv(input_file, output_file)

        self.assertEqual("host-a\n", output_file.getvalue())


if __name__ == "__main__":
    unittest.main()
