import unittest
from importlib.util import find_spec
from unittest.mock import patch

import rshf
from rshf import mcp_server


class GuideTests(unittest.TestCase):
    def test_all_architectures_have_guides(self):
        for name in rshf.list_architectures():
            with self.subTest(name=name):
                self.assertTrue(mcp_server.get_model_guide(name).strip())

    def test_lookup(self):
        with patch('rshf.hub.list_pretrained', return_value=['MVRL/satmae']) as lookup:
            self.assertEqual(mcp_server.list_pretrained(' satmae '), ['MVRL/satmae'])
            lookup.assert_called_once_with('satmae')
        with patch('rshf.hub.list_pretrained', side_effect=OSError('private details')):
            with self.assertRaisesRegex(RuntimeError, 'Hugging Face') as error:
                mcp_server.list_pretrained()
            self.assertNotIn('private details', str(error.exception))


@unittest.skipUnless(find_spec('mcp'), 'requires the mcp extra')
class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_stdio(self):
        import sys

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(command=sys.executable, args=['-m', 'rshf.mcp_server'])
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            tools = await client.list_tools()
            self.assertEqual({tool.name for tool in tools.tools}, {
                'get_model_guide', 'list_architectures', 'list_pretrained',
            })
            names = await client.call_tool('list_architectures', {})
            self.assertIn('satmae', [item.text for item in names.content])
            bad = await client.call_tool('get_model_guide', {'architecture': '../'})
            self.assertTrue(bad.isError)
            guide = await client.call_tool('get_model_guide', {'architecture': 'SatMAE_pre_ms'})
            self.assertEqual(guide.content[0].text, mcp_server.get_model_guide('satmae'))
