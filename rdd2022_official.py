"""Read RDD2022 VOC annotations from the official Figshare archive on demand."""

import io
import json
import struct
import time
import urllib.error
import urllib.request
import zipfile
from collections import OrderedDict
from xml.etree import ElementTree


ARTICLE_API = "https://api.figshare.com/v2/articles/21431547"
ARCHIVE_FILE = "RDD2022_released_through_CRDDC2022.zip"
TARGET_CLASSES = {
    "D00": "longitudinal_crack",
    "D10": "transverse_crack",
    "D20": "alligator_crack",
    "D40": "pothole",
}


def archive_location():
    with urllib.request.urlopen(ARTICLE_API, timeout=45) as response:
        article = json.load(response)
    match = next((item for item in article["files"] if item["name"] == ARCHIVE_FILE), None)
    if match is None:
        raise FileNotFoundError(f"Figshare article does not contain {ARCHIVE_FILE}")
    return match["download_url"], match["size"]


class HTTPRangeFile(io.RawIOBase):
    """Seekable view of a byte range, with a small block cache for ZIP metadata."""

    def __init__(self, url, size, base=0, block_size=1 << 20):
        self.url = url
        self.size = size
        self.base = base
        self.block_size = block_size
        self.position = 0
        self.blocks = OrderedDict()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        elif whence != io.SEEK_SET:
            raise ValueError(f"Invalid whence: {whence}")
        if not 0 <= offset <= self.size:
            raise ValueError(f"Seek outside archive: {offset}")
        self.position = offset
        return offset

    def _block(self, index):
        if index in self.blocks:
            self.blocks.move_to_end(index)
            return self.blocks[index]
        start = self.base + index * self.block_size
        length = min(self.block_size, self.size - index * self.block_size)
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={start}-{start + length - 1}"}
        )
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise IOError("Figshare server did not honor the HTTP Range request")
                    data = response.read()
                if len(data) != length:
                    raise IOError(f"Incomplete archive block at offset {start}")
                break
            except (urllib.error.URLError, TimeoutError, IOError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        self.blocks[index] = data
        if len(self.blocks) > 8:
            self.blocks.popitem(last=False)
        return data

    def read(self, size=-1):
        if size is None or size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        chunks = []
        remaining = size
        while remaining:
            index, start = divmod(self.position, self.block_size)
            block = self._block(index)
            chunk = block[start:start + remaining]
            chunks.append(chunk)
            self.position += len(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)


def stored_entry_start(archive, info):
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"Country archive is not stored directly: {info.filename}")
    archive.fp.seek(info.header_offset)
    header = archive.fp.read(30)
    if header[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP header for {info.filename}")
    name_length, extra_length = struct.unpack_from("<HH", header, 26)
    return info.header_offset + 30 + name_length + extra_length


def parse_annotation(xml):
    root = ElementTree.fromstring(xml)
    objects = []
    for obj in root.findall("object"):
        label = obj.findtext("name")
        if not label:
            raise ValueError("VOC object is missing its class name")
        box = [float(obj.findtext("bndbox/" + field)) for field in
               ("xmin", "ymin", "xmax", "ymax")]
        objects.append({"class": label, "box": box})
    return objects


def target_labels(objects):
    return {TARGET_CLASSES[obj["class"]] for obj in objects
            if obj["class"] in TARGET_CLASSES}


class OfficialAnnotations:
    def __init__(self, url=None, size=None):
        if url is None and size is None:
            url, size = archive_location()
        elif url is None or size is None:
            raise ValueError("Provide both archive URL and size")
        self.url = url
        self.outer = zipfile.ZipFile(HTTPRangeFile(url, size))
        self.countries = {}

    def close(self):
        for archive in self.countries.values():
            archive.close()
        self.outer.close()

    def get(self, country, image_name):
        if country not in self.countries:
            info = self.outer.getinfo(f"RDD2022/{country}.zip")
            base = stored_entry_start(self.outer, info)
            self.countries[country] = zipfile.ZipFile(
                HTTPRangeFile(self.url, info.file_size, base=base)
            )
        name = f"{country}/train/annotations/xmls/{image_name.rsplit('.', 1)[0]}.xml"
        return parse_annotation(self.countries[country].read(name))
