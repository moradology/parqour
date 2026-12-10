"""Inspect the compact-Thrift PageHeaders of a chunk located by PyArrow."""
from collections import Counter


def _varint(stream):
    value = 0
    for shift in range(0, 70, 7):
        byte, = stream.read(1)
        value |= (byte & 127) << shift
        if byte < 128:
            return value
    raise ValueError("oversized page-header varint")


def _integer(stream):
    n = _varint(stream)
    return (n >> 1) ^ -(n & 1)


def _struct(stream):
    # Page headers and their nested statistics contain integers, booleans,
    # binary strings and structs. Binary statistics need no materialization.
    fields = {}
    field = 0
    while True:
        header, = stream.read(1)
        if header == 0:
            return fields
        delta, kind = divmod(header, 16)
        field = field + delta if delta else _integer(stream)
        if kind in (1, 2):
            fields[field] = kind == 1
        elif kind in (4, 5, 6):
            fields[field] = _integer(stream)
        elif kind == 8:
            stream.seek(_varint(stream), 1)
        elif kind == 12:
            fields[field] = _struct(stream)
        else:
            raise ValueError(f"unexpected page-header field type {kind}")


def data_pages(stream, chunk):
    """Count (page version, value encoding ID) pairs without reading page bodies."""
    start = chunk.dictionary_page_offset if chunk.has_dictionary_page else chunk.data_page_offset
    end = start + chunk.total_compressed_size
    stream.seek(start)
    counts = Counter()
    while stream.tell() < end:
        header = _struct(stream)
        if header[1] == 0:  # DataPageHeader.encoding
            counts[1, header[5][2]] += 1
        elif header[1] == 3:  # DataPageHeaderV2.encoding
            counts[2, header[8][4]] += 1
        assert header[3] >= 0
        stream.seek(header[3], 1)
    assert stream.tell() == end, chunk.path_in_schema
    return counts
