# 第 22 輪預先登記：三欄組合的跨標註驗證

原始標註的第 21 輪驗證仍等候新資料。本輪以另一套公開標註檢驗八組 W4 的外部表現，使用同樣的特徵定義。於建立評估集、擬合及計分前登記。

- 目標曲風固定使用第 21 輪資料查核的 Tagtraum CD2C 映射。將 Rock 映到 classic pop and rock，Electronic 映到 dance and electronica，Jazz／Blues 映到 jazz and blues，RnB／Reggae 映到 soul and reggae，Folk、Metal、Pop、Punk 對應同名欄位。其餘 Tagtraum 類別排除。兩套標註在重疊錄音上的映射一致率為 62.3%。模型訓練標籤仍用原題類別。
- 使用第 21 輪查核選出的去重 Lakh HDF5 索引候選。須有原版 musiXmatch 詞袋、124 維 Marsyas、Lakh 所存原版 HDF5 的 12 維 Echo Nest 音色均值、12 維母體變異數，以及同一 HDF5 的 tempo、loudness、duration。核對 HDF5 內 track ID、尺寸和數值。若 HDF5 缺失或無效，記錄各類減少量，依已凍結的候選順序保留其餘合格歌曲。涵蓋八類才計分。
- 沿用原三個分割與第 19 輪評估集的歌手、錄音排除規則。沿用 Tagtraum 候選查核的錄音去重和群組規則。驗證來源和候選重建後凍結匿名特徵與標籤。只用原 train 的 7,678 首及 492 個歌手群擬合。固定第 20 輪 W4 的全部前處理、歌手等權 logistic regression `C=4`、`max_iter=5000` 及 1/√3 的數值欄尺度。凍結八組預測後開啟本輪標籤。
- 報各組逐首 accuracy、balanced accuracy、macro-F1、各類召回、各類歌曲與歌手群數。以相同歌手抽樣、固定種子 15，取 10,000 次含八類的配對重抽，報每組相對 W4 的逐首及 balanced accuracy 增量與 95% 區間。沿用第 20 輪方式描述三欄平均增量與交互作用。
- 主要比較仍是全三欄相對 tempo + duration。按第 21 輪方法報兩個雙側 97.5% 區間及逐首 +0.25、balanced accuracy +0.50 個百分點的實用門檻。本輪判定的含義限於跨標註情境。若區間跨過門檻，結果判為不確定。少數類別的獨立歌手數與逐類召回供描述。
