import unittest

from correct_rdd2022_labels import correction_rows
from rdd2022_official import HTTPRangeFile, parse_annotation, target_labels


class AnnotationTests(unittest.TestCase):
    def test_only_official_four_classes_are_targets(self):
        xml = b"""<annotation>
          <object><name>Repair</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>3</xmax><ymax>4</ymax></bndbox></object>
          <object><name>D43</name><bndbox><xmin>5</xmin><ymin>6</ymin><xmax>7</xmax><ymax>8</ymax></bndbox></object>
          <object><name>D40</name><bndbox><xmin>9</xmin><ymin>10</ymin><xmax>11</xmax><ymax>12</ymax></bndbox></object>
        </annotation>"""
        objects = parse_annotation(xml)
        self.assertEqual([item["class"] for item in objects], ["Repair", "D43", "D40"])
        self.assertEqual(target_labels(objects), {"pothole"})

    def test_decimal_box_coordinates(self):
        xml = b"<annotation><object><name>D00</name><bndbox>" \
              b"<xmin>1.25</xmin><ymin>2</ymin><xmax>3</xmax><ymax>4</ymax>" \
              b"</bndbox></object></annotation>"
        self.assertEqual(parse_annotation(xml)[0]["box"][0], 1.25)

    def test_correction_retains_mirror_label_in_audit(self):
        class FakeAnnotations:
            def get(self, country, image):
                self.assert_valid(country, image)
                return [{"class": "Repair", "box": [1, 2, 3, 4]}]

            @staticmethod
            def assert_valid(country, image):
                assert country == "China_Drone"
                assert image == "China_Drone_002185.jpg"

        rows = [{"image": "China_Drone_002185.jpg", "scene": "China_Drone",
                 "source": "mirror", "labels": "pothole"}]
        corrected, audit = correction_rows(rows, FakeAnnotations())
        self.assertEqual(corrected[0]["labels"], "normal")
        self.assertEqual(audit[0]["mirror_labels"], "pothole")
        self.assertEqual(audit[0]["official_classes"], "Repair")

    def test_seekable_range_view(self):
        class FakeRangeFile(HTTPRangeFile):
            def _block(self, index):
                return b"abcdefghij"[index * self.block_size:(index + 1) * self.block_size]

        stream = FakeRangeFile("unused", 10, block_size=4)
        stream.seek(-3, 2)
        self.assertEqual(stream.read(), b"hij")
        stream.seek(2)
        self.assertEqual(stream.read(5), b"cdefg")


if __name__ == "__main__":
    unittest.main()
