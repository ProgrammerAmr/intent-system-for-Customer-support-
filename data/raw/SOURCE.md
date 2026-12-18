# Raw data source

Banking77, published by PolyAI. **Never edit these files.**

| Item | Value |
| --- | --- |
| Repository | https://github.com/PolyAI-LDN/task-specific-datasets |
| Folder | `banking_data/` |
| Commit | `57ec275d8078af65b7731c2a98be812d844a6d6b` |
| Licence | [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) |
| Downloaded | 2026-12-18 |

## Files

Rows are data rows counted with a CSV parser, without the header. Some messages
span several lines, so counting lines gives a different number.

| File | Rows | SHA-256 |
| --- | --: | --- |
| `train.csv` | 10,003 | `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b` |
| `test.csv` | 3,080 | `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d` |

The files use CRLF line endings. `.gitattributes` stops Git from converting them.

## How they were downloaded

Each file was fetched once, unchanged, from:

```text
https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/train.csv
https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/57ec275d8078af65b7731c2a98be812d844a6d6b/banking_data/test.csv
```

The files are committed, so a clone already has them. To check them:

```text
python -m banking_data.source
```

## Citation

Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., and Vulić, I. (2020).
Efficient Intent Detection with Dual Sentence Encoders. In *Proceedings of the
2nd Workshop on NLP for Conversational AI*. https://arxiv.org/abs/2003.04807
