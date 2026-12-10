// PyArrow's bundled libparquet exposes the physical streams before Arrow's
// logical conversions (including INT96 overflow and LIST/MAP normalization).
#include <parquet/column_reader.h>
#include <parquet/file_reader.h>
#include <parquet/page_index.h>

#include <array>
#include <bit>
#include <iostream>
#include <string>
#include <type_traits>

namespace pq = parquet;

void hex(const void* data, size_t length) {
  constexpr char digits[] = "0123456789abcdef";
  auto bytes = static_cast<const unsigned char*>(data);
  for (size_t i = 0; i < length; ++i)
    std::cout << digits[bytes[i] >> 4] << digits[bytes[i] & 15];
}

template <typename D>
void slots(pq::ColumnReader* reader) {
  auto col = static_cast<pq::TypedColumnReader<D>*>(reader);
  using T = typename D::c_type;
  constexpr int batch = 512;
  std::array<T, batch> values;
  std::array<int16_t, batch> defs{}, reps{};
  while (col->HasNext()) {
    int64_t count, used = 0;
    auto n = col->ReadBatch(batch, defs.data(), reps.data(), values.data(), &count);
    for (int64_t j = 0; j < n; ++j) {
      std::cout << defs[j] << '\t' << reps[j];
      if (defs[j] == col->descr()->max_definition_level()) {
        const auto& value = values.at(used++);
        std::cout << '\t';
        if constexpr (std::is_same_v<T, pq::ByteArray>)
          hex(value.ptr, value.len);
        else if constexpr (std::is_same_v<T, pq::FixedLenByteArray>)
          hex(value.ptr, col->descr()->type_length());
        else if constexpr (std::is_same_v<T, pq::Int96>) {
          for (uint32_t word : value.value) {
            for (int shift = 0; shift < 32; shift += 8) {
              uint8_t byte = word >> shift;
              hex(&byte, 1);
            }
          }
        } else if constexpr (std::is_same_v<T, float>)
          std::cout << std::bit_cast<uint32_t>(value);
        else if constexpr (std::is_same_v<T, double>)
          std::cout << std::bit_cast<uint64_t>(value);
        else
          std::cout << value;
      }
      std::cout << '\n';
    }
    if (used != count) throw std::runtime_error("physical value count mismatch");
  }
}

void read(const char* path, int projection) {
  auto file = pq::ParquetFileReader::OpenFile(path, false);
  auto meta = file->metadata();
  std::cout << "F\t" << meta->num_rows() << '\t' << meta->num_row_groups()
            << '\t' << meta->num_columns() << '\n';
  for (int i = 0; i < meta->num_columns(); ++i) {
    if (projection >= 0 && i != projection) continue;
    auto col = meta->schema()->Column(i);
    std::cout << "S\t" << i << '\t' << pq::TypeToString(col->physical_type())
              << '\t' << col->max_definition_level() << '\t' << col->max_repetition_level()
              << '\t' << col->type_length() << '\t' << col->type_precision()
              << '\t' << col->type_scale() << '\t' << pq::ConvertedTypeToString(col->converted_type());
    auto components = col->path();
    for (const auto& name : components->ToDotVector()) {
      std::cout << '\t';
      hex(name.data(), name.size());
    }
    std::cout << '\n';
  }
  for (int g = 0; g < meta->num_row_groups(); ++g) {
    auto group = file->RowGroup(g);
    std::cout << "G\t" << g << '\t' << group->metadata()->num_rows() << '\n';
    for (int i = 0; i < meta->num_columns(); ++i) {
      if (projection >= 0 && i != projection) continue;
      std::cout << "L\t" << i << '\n';
      // Arrow 26's ColumnReader treats an empty data page as end-of-stream.
      // Filter only pages with zero slots so subsequent pages remain visible.
      auto pages = group->GetColumnPageReader(i);
      pages->set_data_page_filter([](const pq::DataPageStats& page) {
        return page.num_values == 0;
      });
      auto col = pq::ColumnReader::Make(meta->schema()->Column(i), std::move(pages));
      switch (col->type()) {
        case pq::Type::BOOLEAN: slots<pq::BooleanType>(col.get()); break;
        case pq::Type::INT32: slots<pq::Int32Type>(col.get()); break;
        case pq::Type::INT64: slots<pq::Int64Type>(col.get()); break;
        case pq::Type::INT96: slots<pq::Int96Type>(col.get()); break;
        case pq::Type::FLOAT: slots<pq::FloatType>(col.get()); break;
        case pq::Type::DOUBLE: slots<pq::DoubleType>(col.get()); break;
        case pq::Type::BYTE_ARRAY: slots<pq::ByteArrayType>(col.get()); break;
        case pq::Type::FIXED_LEN_BYTE_ARRAY: slots<pq::FLBAType>(col.get()); break;
        default: throw std::runtime_error("unknown physical type");
      }
    }
  }
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  std::ios::sync_with_stdio(false);
  try {
    if (std::string(argv[2]) == "--page-counts") {
      auto file = pq::ParquetFileReader::OpenFile(argv[1], false);
      auto index = file->GetPageIndexReader();
      for (int g = 0; g < file->metadata()->num_row_groups(); ++g) {
        auto group = index->RowGroup(g);
        for (int i = 0; i < file->metadata()->num_columns(); ++i) {
          auto offsets = group->GetOffsetIndex(i);
          if (!offsets) throw std::runtime_error("missing offset index");
          std::cout << offsets->page_locations().size() << '\n';
        }
      }
    } else {
      read(argv[1], std::stoi(argv[2]));
    }
  } catch (const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
  }
}
