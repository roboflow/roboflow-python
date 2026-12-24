import io
import unittest
from contextlib import redirect_stdout

import roboflow
from roboflow.config import APP_URL


class TestPlaceholderKey(unittest.TestCase):
    def printed(self, **notebook):
        output = io.StringIO()
        with redirect_stdout(output):
            rf = roboflow.Roboflow(api_key="YOUR_API_KEY", **notebook)
        self.assertTrue(rf.onboarding)
        return output.getvalue()

    def test_links_to_the_api_keys_page(self):
        self.assertEqual(
            self.printed(),
            f"upload and label your dataset, and get an API KEY here: {APP_URL}/settings/api\n",
        )

    def test_names_the_notebook_that_it_was_given(self):
        printed = self.printed(model_format="yolov5", notebook="yolov5 & friends")

        self.assertTrue(printed.endswith(f" {APP_URL}/settings/api?ref=yolov5%20%26%20friends\n"), printed)


if __name__ == "__main__":
    unittest.main()
