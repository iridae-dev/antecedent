| workload | scenario | cache | alternate | metric | n | median | min | max | spread | MAD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| engineering-compile | codec | warm | - | wall s | 3 | 319.85 | 300.89 | 321.30 | 6.4% | 1.45 |
| engineering-compile | codec | warm | - | cpu s | 3 | 2104.98 | 2091.70 | 2114.36 | 1.1% | 9.38 |
| engineering-compile | codec | warm | - | peak RSS bytes | 3 | 5805 MiB | 5804 MiB | 5922 MiB | 2.0% | 1 MiB |
| engineering-compile | codec | warm | - | rebuilt units | 3 | 209 | 209 | 209 | 0.0% | 0 |
| engineering-compile | codec | warm | - | critical path s | 3 | 304.79 | 285.82 | 306.36 | 6.7% | 1.57 |
top units for engineering-compile/codec/warm: antecedent_estimate:bin 241.403s, antecedent:bin 124.711s, antecedent:lib 92.569s, _native:bin 72.502s, antecedent_estimate:lib 66.216s
| engineering-compile | facade-body | warm | - | wall s | 3 | 167.30 | 163.93 | 173.69 | 5.8% | 3.37 |
| engineering-compile | facade-body | warm | - | cpu s | 3 | 845.91 | 840.67 | 857.46 | 2.0% | 5.24 |
| engineering-compile | facade-body | warm | - | peak RSS bytes | 3 | 5800 MiB | 5799 MiB | 5800 MiB | 0.0% | 1 MiB |
| engineering-compile | facade-body | warm | - | rebuilt units | 3 | 114 | 114 | 114 | 0.0% | 0 |
| engineering-compile | facade-body | warm | - | critical path s | 3 | 152.17 | 149.11 | 158.59 | 6.2% | 3.06 |
top units for engineering-compile/facade-body/warm: antecedent:bin 123.572s, _native:bin 80.193s, antecedent:lib 51.074s, suite_engineering_06:bin 22.089s, suite_engineering_07:bin 21.106s
| engineering-compile | native-binding | warm | - | wall s | 3 | 69.61 | 69.28 | 69.72 | 0.6% | 0.12 |
| engineering-compile | native-binding | warm | - | cpu s | 3 | 114.03 | 113.83 | 114.05 | 0.2% | 0.02 |
| engineering-compile | native-binding | warm | - | peak RSS bytes | 3 | 5440 MiB | 5438 MiB | 5446 MiB | 0.2% | 2 MiB |
| engineering-compile | native-binding | warm | - | rebuilt units | 3 | 1 | 1 | 1 | 0.0% | 0 |
| engineering-compile | native-binding | warm | - | critical path s | 3 | 54.66 | 54.42 | 54.78 | 0.7% | 0.12 |
top units for engineering-compile/native-binding/warm: _native:bin 54.661s
| engineering-compile | noop | cold | - | wall s | 3 | 483.63 | 465.74 | 497.61 | 6.6% | 13.98 |
| engineering-compile | noop | cold | - | cpu s | 3 | 3632.76 | 3629.45 | 3641.86 | 0.3% | 3.31 |
| engineering-compile | noop | cold | - | peak RSS bytes | 3 | 5803 MiB | 5794 MiB | 6690 MiB | 15.4% | 9 MiB |
| engineering-compile | noop | cold | - | rebuilt units | 3 | 610 | 610 | 610 | 0.0% | 0 |
| engineering-compile | noop | cold | - | critical path s | 3 | 467.31 | 449.76 | 481.71 | 6.8% | 14.40 |
top units for engineering-compile/noop/cold: antecedent_estimate:bin 208.188s, antecedent_estimate:lib 173.132s, antecedent:bin 132.381s, _native:bin 111.314s, antecedent:lib 89.897s
| engineering-compile | noop | deps-warm | - | wall s | 3 | 440.13 | 427.71 | 444.70 | 3.9% | 4.56 |
| engineering-compile | noop | deps-warm | - | cpu s | 3 | 3285.65 | 3270.46 | 3333.88 | 1.9% | 15.20 |
| engineering-compile | noop | deps-warm | - | peak RSS bytes | 3 | 5803 MiB | 5803 MiB | 5804 MiB | 0.0% | 0 MiB |
| engineering-compile | noop | deps-warm | - | rebuilt units | 3 | 331 | 331 | 331 | 0.0% | 0 |
| engineering-compile | noop | deps-warm | - | critical path s | 3 | 424.55 | 412.17 | 429.38 | 4.1% | 4.83 |
top units for engineering-compile/noop/deps-warm: antecedent_estimate:bin 291.371s, antecedent_estimate:lib 174.407s, antecedent:bin 148.164s, _native:bin 123.092s, antecedent_identify:bin 94.994s
| engineering-compile | noop | warm | - | wall s | 3 | 14.77 | 14.75 | 14.78 | 0.2% | 0.01 |
| engineering-compile | noop | warm | - | cpu s | 3 | 20.03 | 20.01 | 20.06 | 0.3% | 0.03 |
| engineering-compile | noop | warm | - | peak RSS bytes | 3 | 204 MiB | 203 MiB | 206 MiB | 1.7% | 1 MiB |
| engineering-compile | noop | warm | - | rebuilt units | 3 | 0 | 0 | 0 | 0.0% | 0 |
| engineering-compile | noop | warm | - | critical path s | 3 | 0.00 | 0.00 | 0.00 | 0.0% | 0.00 |
| engineering-compile | numerical-kernel | warm | - | wall s | 3 | 391.73 | 390.74 | 394.18 | 0.9% | 1.00 |
| engineering-compile | numerical-kernel | warm | - | cpu s | 3 | 3026.08 | 3016.23 | 3067.26 | 1.7% | 9.85 |
| engineering-compile | numerical-kernel | warm | - | peak RSS bytes | 3 | 5928 MiB | 5806 MiB | 6629 MiB | 13.9% | 122 MiB |
| engineering-compile | numerical-kernel | warm | - | rebuilt units | 3 | 311 | 311 | 311 | 0.0% | 0 |
| engineering-compile | numerical-kernel | warm | - | critical path s | 3 | 376.71 | 375.78 | 379.10 | 0.9% | 0.93 |
top units for engineering-compile/numerical-kernel/warm: antecedent_estimate:bin 155.777s, antecedent_estimate:lib 144.988s, antecedent:bin 125.239s, _native:bin 123.857s, antecedent_identify:bin 88.79s
| engineering-compile | standing-refresh | warm | - | wall s | 3 | 307.52 | 305.66 | 329.98 | 7.9% | 1.86 |
| engineering-compile | standing-refresh | warm | - | cpu s | 3 | 2098.05 | 2095.98 | 2107.22 | 0.5% | 2.07 |
| engineering-compile | standing-refresh | warm | - | peak RSS bytes | 3 | 5803 MiB | 5801 MiB | 5805 MiB | 0.1% | 2 MiB |
| engineering-compile | standing-refresh | warm | - | rebuilt units | 3 | 209 | 209 | 209 | 0.0% | 0 |
| engineering-compile | standing-refresh | warm | - | critical path s | 3 | 292.61 | 290.64 | 315.05 | 8.3% | 1.97 |
top units for engineering-compile/standing-refresh/warm: antecedent_estimate:bin 244.285s, antecedent:bin 126.813s, antecedent:lib 92.047s, _native:bin 76.576s, antecedent_estimate:lib 66.081s
| engineering-extension | codec | warm | - | wall s | 3 | 195.04 | 193.88 | 195.54 | 0.9% | 0.49 |
| engineering-extension | codec | warm | - | cpu s | 3 | 640.80 | 637.61 | 650.47 | 2.0% | 3.19 |
| engineering-extension | codec | warm | - | peak RSS bytes | 3 | 5717 MiB | 5695 MiB | 5741 MiB | 0.8% | 22 MiB |
| engineering-extension | codec | warm | - | rebuilt units | 3 | 47 | 47 | 47 | 0.0% | 0 |
| engineering-extension | codec | warm | - | critical path s | 3 | 192.00 | 190.86 | 192.50 | 0.9% | 0.50 |
top units for engineering-extension/codec/warm: _native:cdylib 57.618s, antecedent_estimate:lib 57.409s, antecedent:lib 48.789s, antecedent_io_core:lib 27.719s, antecedent_io:lib 22.838s
| engineering-extension | facade-body | warm | - | wall s | 3 | 117.45 | 116.56 | 119.21 | 2.2% | 0.89 |
| engineering-extension | facade-body | warm | - | cpu s | 3 | 304.69 | 303.85 | 306.61 | 0.9% | 0.83 |
| engineering-extension | facade-body | warm | - | peak RSS bytes | 3 | 5704 MiB | 5704 MiB | 5707 MiB | 0.1% | 1 MiB |
| engineering-extension | facade-body | warm | - | rebuilt units | 3 | 42 | 42 | 42 | 0.0% | 0 |
| engineering-extension | facade-body | warm | - | critical path s | 3 | 114.43 | 113.54 | 116.15 | 2.3% | 0.89 |
top units for engineering-extension/facade-body/warm: _native:cdylib 60.321s, antecedent:lib 47.819s, compiler_route_probe:bin 4.208s, staged_static_kinds:bin 4.115s, delayed_entry_incidence:bin 4.106s
| engineering-extension | native-binding | warm | - | wall s | 3 | 58.31 | 58.18 | 58.33 | 0.3% | 0.02 |
| engineering-extension | native-binding | warm | - | cpu s | 3 | 96.09 | 96.02 | 96.10 | 0.1% | 0.02 |
| engineering-extension | native-binding | warm | - | peak RSS bytes | 3 | 5748 MiB | 5727 MiB | 5781 MiB | 0.9% | 20 MiB |
| engineering-extension | native-binding | warm | - | rebuilt units | 3 | 1 | 1 | 1 | 0.0% | 0 |
| engineering-extension | native-binding | warm | - | critical path s | 3 | 55.24 | 55.11 | 55.27 | 0.3% | 0.04 |
top units for engineering-extension/native-binding/warm: _native:cdylib 55.237s
| engineering-extension | noop | cold | - | wall s | 3 | 274.09 | 271.08 | 275.09 | 1.5% | 1.00 |
| engineering-extension | noop | cold | - | cpu s | 3 | 1410.17 | 1408.50 | 1414.91 | 0.5% | 1.68 |
| engineering-extension | noop | cold | - | peak RSS bytes | 3 | 5699 MiB | 5698 MiB | 5715 MiB | 0.3% | 1 MiB |
| engineering-extension | noop | cold | - | rebuilt units | 3 | 351 | 351 | 351 | 0.0% | 0 |
| engineering-extension | noop | cold | - | critical path s | 3 | 270.91 | 267.95 | 271.97 | 1.5% | 1.06 |
top units for engineering-extension/noop/cold: _native:cdylib 59.475s, antecedent_estimate:lib 57.52s, antecedent_identify:lib 51.881s, antecedent:lib 49.271s, parquet:lib 47.15s
| engineering-extension | noop | warm | - | wall s | 3 | 2.95 | 2.93 | 2.98 | 1.5% | 0.02 |
| engineering-extension | noop | warm | - | cpu s | 3 | 2.39 | 2.38 | 2.42 | 1.7% | 0.01 |
| engineering-extension | noop | warm | - | peak RSS bytes | 3 | 610 MiB | 610 MiB | 610 MiB | 0.0% | 0 MiB |
| engineering-extension | noop | warm | - | rebuilt units | 3 | 0 | 0 | 0 | 0.0% | 0 |
| engineering-extension | noop | warm | - | critical path s | 3 | 0.00 | 0.00 | 0.00 | 0.0% | 0.00 |
| engineering-extension | numerical-kernel | warm | - | wall s | 3 | 219.03 | 217.93 | 220.75 | 1.3% | 1.10 |
| engineering-extension | numerical-kernel | warm | - | cpu s | 3 | 928.12 | 925.79 | 938.86 | 1.4% | 2.33 |
| engineering-extension | numerical-kernel | warm | - | peak RSS bytes | 3 | 5705 MiB | 5688 MiB | 5705 MiB | 0.3% | 0 MiB |
| engineering-extension | numerical-kernel | warm | - | rebuilt units | 3 | 65 | 65 | 65 | 0.0% | 0 |
| engineering-extension | numerical-kernel | warm | - | critical path s | 3 | 216.01 | 214.92 | 217.73 | 1.3% | 1.09 |
top units for engineering-extension/numerical-kernel/warm: _native:cdylib 61.037s, antecedent_estimate:lib 57.3s, antecedent:lib 49.077s, antecedent_io_core:lib 30.864s, antecedent_identify:lib 30.711s
| engineering-extension | standing-refresh | warm | - | wall s | 3 | 192.21 | 191.21 | 193.26 | 1.1% | 1.00 |
| engineering-extension | standing-refresh | warm | - | cpu s | 3 | 640.33 | 639.49 | 640.60 | 0.2% | 0.26 |
| engineering-extension | standing-refresh | warm | - | peak RSS bytes | 3 | 5702 MiB | 5695 MiB | 5714 MiB | 0.3% | 6 MiB |
| engineering-extension | standing-refresh | warm | - | rebuilt units | 3 | 47 | 47 | 47 | 0.0% | 0 |
| engineering-extension | standing-refresh | warm | - | critical path s | 3 | 189.17 | 188.16 | 190.23 | 1.1% | 1.01 |
top units for engineering-extension/standing-refresh/warm: _native:cdylib 61.825s, antecedent_estimate:lib 57.326s, antecedent:lib 48.777s, antecedent_io_core:lib 27.657s, antecedent_io:lib 22.629s
| focused-test | codec | warm | - | wall s | 3 | 186.99 | 180.65 | 189.76 | 4.9% | 2.77 |
| focused-test | codec | warm | - | cpu s | 3 | 1064.10 | 1063.05 | 1077.23 | 1.3% | 1.05 |
| focused-test | codec | warm | - | peak RSS bytes | 3 | 5204 MiB | 5204 MiB | 5273 MiB | 1.3% | 0 MiB |
| focused-test | codec | warm | - | rebuilt units | 3 | 7 | 7 | 7 | 0.0% | 0 |
| focused-test | codec | warm | - | critical path s | 3 | 178.35 | 171.97 | 181.12 | 5.1% | 2.77 |
top units for focused-test/codec/warm: antecedent_io_core:lib 120.228s, antecedent_io:lib 108.013s, antecedent:lib 70.554s, antecedent_estimate:lib 63.166s, antecedent_design:lib 22.052s
| focused-test | facade-body | warm | - | wall s | 3 | 66.98 | 66.97 | 68.07 | 1.6% | 0.02 |
| focused-test | facade-body | warm | - | cpu s | 3 | 125.79 | 125.74 | 126.87 | 0.9% | 0.05 |
| focused-test | facade-body | warm | - | peak RSS bytes | 3 | 5600 MiB | 5599 MiB | 5603 MiB | 0.1% | 0 MiB |
| focused-test | facade-body | warm | - | rebuilt units | 3 | 2 | 2 | 2 | 0.0% | 0 |
| focused-test | facade-body | warm | - | critical path s | 3 | 58.32 | 58.24 | 59.41 | 2.0% | 0.08 |
top units for focused-test/facade-body/warm: antecedent:lib 49.96s, suite_engineering_09:bin 8.321s
| focused-test | noop | cold | - | wall s | 3 | 243.30 | 237.28 | 245.26 | 3.3% | 1.96 |
| focused-test | noop | cold | - | cpu s | 3 | 1329.46 | 1323.52 | 1334.82 | 0.9% | 5.36 |
| focused-test | noop | cold | - | peak RSS bytes | 3 | 5264 MiB | 5199 MiB | 5269 MiB | 1.3% | 4 MiB |
| focused-test | noop | cold | - | rebuilt units | 3 | 211 | 211 | 211 | 0.0% | 0 |
| focused-test | noop | cold | - | critical path s | 3 | 228.28 | 227.71 | 234.34 | 2.9% | 0.57 |
top units for focused-test/noop/cold: antecedent_io_core:lib 121.051s, antecedent_io:lib 108.621s, antecedent:lib 70.462s, antecedent_estimate:lib 62.829s, faer:lib 31.152s
| focused-test | noop | warm | - | wall s | 3 | 8.53 | 8.53 | 8.56 | 0.3% | 0.00 |
| focused-test | noop | warm | - | cpu s | 3 | 30.62 | 30.62 | 30.65 | 0.1% | 0.00 |
| focused-test | noop | warm | - | peak RSS bytes | 3 | 446 MiB | 445 MiB | 446 MiB | 0.3% | 0 MiB |
| focused-test | noop | warm | - | rebuilt units | 3 | 0 | 0 | 0 | 0.0% | 0 |
| focused-test | noop | warm | - | critical path s | 3 | 0.00 | 0.00 | 0.00 | 0.0% | 0.00 |
| focused-test | numerical-kernel | warm | - | wall s | 3 | 203.18 | 202.96 | 204.99 | 1.0% | 0.22 |
| focused-test | numerical-kernel | warm | - | cpu s | 3 | 1159.80 | 1159.54 | 1167.43 | 0.7% | 0.27 |
| focused-test | numerical-kernel | warm | - | peak RSS bytes | 3 | 5262 MiB | 5257 MiB | 5275 MiB | 0.3% | 5 MiB |
| focused-test | numerical-kernel | warm | - | rebuilt units | 3 | 19 | 19 | 19 | 0.0% | 0 |
| focused-test | numerical-kernel | warm | - | critical path s | 3 | 194.57 | 194.35 | 196.43 | 1.1% | 0.23 |
top units for focused-test/numerical-kernel/warm: antecedent_io_core:lib 118.842s, antecedent_io:lib 108.736s, antecedent:lib 70.338s, antecedent_estimate:lib 63.001s, antecedent_design:lib 22.145s
| focused-test | standing-refresh | warm | - | wall s | 3 | 188.51 | 187.30 | 190.00 | 1.4% | 1.22 |
| focused-test | standing-refresh | warm | - | cpu s | 3 | 1064.44 | 1064.41 | 1070.84 | 0.6% | 0.03 |
| focused-test | standing-refresh | warm | - | peak RSS bytes | 3 | 5277 MiB | 5196 MiB | 5372 MiB | 3.3% | 81 MiB |
| focused-test | standing-refresh | warm | - | rebuilt units | 3 | 7 | 7 | 7 | 0.0% | 0 |
| focused-test | standing-refresh | warm | - | critical path s | 3 | 179.89 | 178.75 | 181.33 | 1.4% | 1.14 |
top units for focused-test/standing-refresh/warm: antecedent_io_core:lib 118.93s, antecedent_io:lib 109.655s, antecedent:lib 69.93s, antecedent_estimate:lib 62.896s, antecedent_design:lib 22.108s
| release-rust | noop | cold | - | wall s | 3 | 272.86 | 266.43 | 273.64 | 2.6% | 0.78 |
| release-rust | noop | cold | - | cpu s | 3 | 1484.96 | 1464.94 | 1488.99 | 1.6% | 4.03 |
| release-rust | noop | cold | - | peak RSS bytes | 3 | 7293 MiB | 7286 MiB | 7307 MiB | 0.3% | 7 MiB |
| release-rust | noop | cold | - | rebuilt units | 3 | 185 | 185 | 185 | 0.0% | 0 |
| release-rust | noop | cold | - | critical path s | 3 | 263.24 | 256.12 | 272.26 | 6.1% | 7.11 |
top units for release-rust/noop/cold: antecedent_design:lib 174.696s, antecedent_estimate:lib 146.552s, antecedent:lib 119.183s, antecedent_io_core:lib 74.216s, antecedent_io:lib 51.781s
| release-rust | noop | deps-warm | - | wall s | 3 | 229.48 | 227.37 | 229.53 | 0.9% | 0.06 |
| release-rust | noop | deps-warm | - | cpu s | 3 | 1248.85 | 1236.42 | 1256.07 | 1.6% | 7.22 |
| release-rust | noop | deps-warm | - | peak RSS bytes | 3 | 7301 MiB | 7227 MiB | 7353 MiB | 1.7% | 52 MiB |
| release-rust | noop | deps-warm | - | rebuilt units | 3 | 21 | 21 | 21 | 0.0% | 0 |
| release-rust | noop | deps-warm | - | critical path s | 3 | 229.16 | 227.06 | 229.20 | 0.9% | 0.04 |
top units for release-rust/noop/deps-warm: antecedent_design:lib 174.029s, antecedent_estimate:lib 145.07s, antecedent:lib 119.264s, antecedent_io_core:lib 74.536s, antecedent_io:lib 52.229s
| release-rust | standing-refresh | warm | - | wall s | 3 | 203.20 | 202.53 | 206.12 | 1.8% | 0.67 |
| release-rust | standing-refresh | warm | - | cpu s | 3 | 1019.00 | 1007.20 | 1020.33 | 1.3% | 1.33 |
| release-rust | standing-refresh | warm | - | peak RSS bytes | 3 | 7303 MiB | 7288 MiB | 7314 MiB | 0.4% | 11 MiB |
| release-rust | standing-refresh | warm | - | rebuilt units | 3 | 6 | 6 | 6 | 0.0% | 0 |
| release-rust | standing-refresh | warm | - | critical path s | 3 | 202.98 | 202.30 | 205.68 | 1.7% | 0.68 |
top units for release-rust/standing-refresh/warm: antecedent_design:lib 175.601s, antecedent_estimate:lib 147.551s, antecedent:lib 122.384s, antecedent_io_core:lib 71.507s, antecedent_io:lib 52.387s
| release-wheel | noop | cold | - | wall s | 3 | 624.06 | 617.67 | 639.63 | 3.5% | 6.39 |
| release-wheel | noop | cold | - | cpu s | 3 | 3691.14 | 3679.38 | 3734.01 | 1.5% | 11.75 |
| release-wheel | noop | cold | - | peak RSS bytes | 3 | 13410 MiB | 13348 MiB | 13431 MiB | 0.6% | 21 MiB |
| release-wheel | noop | cold | - | rebuilt units | 3 | 273 | 273 | 273 | 0.0% | 0 |
| release-wheel | noop | cold | - | critical path s | 3 | 619.94 | 613.30 | 635.67 | 3.6% | 6.64 |
top units for release-wheel/noop/cold: _native:cdylib 340.454s, antecedent_design:lib 180.123s, antecedent_estimate:lib 150.878s, antecedent:lib 123.552s, antecedent_io_core:lib 73.812s
| release-wheel | noop | deps-warm | - | wall s | 3 | 569.84 | 553.44 | 587.16 | 5.9% | 16.40 |
| release-wheel | noop | deps-warm | - | cpu s | 3 | 3369.84 | 3311.71 | 3427.14 | 3.4% | 57.30 |
| release-wheel | noop | deps-warm | - | peak RSS bytes | 3 | 13453 MiB | 13445 MiB | 14617 MiB | 8.7% | 8 MiB |
| release-wheel | noop | deps-warm | - | rebuilt units | 3 | 24 | 24 | 24 | 0.0% | 0 |
| release-wheel | noop | deps-warm | - | critical path s | 3 | 565.84 | 549.46 | 583.22 | 6.0% | 16.38 |
top units for release-wheel/noop/deps-warm: _native:cdylib 330.468s, antecedent_design:lib 175.983s, antecedent_estimate:lib 147.377s, antecedent:lib 120.043s, antecedent_io_core:lib 74.645s
| release-wheel | standing-refresh | warm | - | wall s | 3 | 504.63 | 504.48 | 505.83 | 0.3% | 0.15 |
| release-wheel | standing-refresh | warm | - | cpu s | 3 | 2992.18 | 2985.96 | 2998.90 | 0.4% | 6.22 |
| release-wheel | standing-refresh | warm | - | peak RSS bytes | 3 | 13418 MiB | 13267 MiB | 13436 MiB | 1.3% | 19 MiB |
| release-wheel | standing-refresh | warm | - | rebuilt units | 3 | 7 | 7 | 7 | 0.0% | 0 |
| release-wheel | standing-refresh | warm | - | critical path s | 3 | 500.71 | 500.68 | 501.73 | 0.2% | 0.03 |
top units for release-wheel/standing-refresh/warm: _native:cdylib 309.717s, antecedent_design:lib 163.931s, antecedent_estimate:lib 138.129s, antecedent:lib 111.927s, antecedent_io_core:lib 67.589s
