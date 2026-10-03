"""Regression checks for the synchronous SGLang lm-eval HTTP adapter."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests
from lm_eval.models.sglang_generate_API import SGLANGGENERATEAPI
from tenacity import retry, stop_after_attempt, wait_none

from evaluations.__main__ import install_sglang_sync_request_timeout


class SGLangSyncTimeoutTest(unittest.TestCase):
    def test_batch_payload_has_timeout_and_retries_without_mutating_kwargs(self):
        client = SimpleNamespace(
            base_url="http://127.0.0.1:12345/generate",
            header={"x-test": "yes"},
            verify_certificate=False,
            timeout=7,
            _seed=0,
            eos_string="</s>",
            create_message=lambda messages: messages,
            _create_payload=lambda messages, **kwargs: {
                "input_ids": messages,
                "sampling_params": kwargs["gen_kwargs"],
            },
        )
        response = Mock()
        response.json.return_value = [{"text": "ok"}]
        response.raise_for_status.return_value = None
        kwargs = {"max_gen_toks": 16, "temperature": 0}

        with patch.object(SGLANGGENERATEAPI, "model_call"), patch(
            "requests.post", side_effect=[requests.Timeout("lost"), response]
        ) as post:
            install_sglang_sync_request_timeout()
            call = retry(stop=stop_after_attempt(2), wait=wait_none(), reraise=True)(
                SGLANGGENERATEAPI.model_call
            )
            result = call(client, messages=([1, 2, 3],), gen_kwargs=kwargs)

        self.assertEqual(result, [{"text": "ok"}])
        self.assertEqual(post.call_count, 2)
        for invocation in post.call_args_list:
            self.assertEqual(invocation.kwargs["timeout"], 7)
            self.assertEqual(invocation.kwargs["json"]["input_ids"], ([1, 2, 3],))
            self.assertEqual(invocation.kwargs["json"]["sampling_params"], kwargs)
        self.assertEqual(kwargs, {"max_gen_toks": 16, "temperature": 0})


if __name__ == "__main__":
    unittest.main()
