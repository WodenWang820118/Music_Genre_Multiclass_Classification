# 第 18 輪預先登記：第 17 輪的獨立資料確認

登記日期 2026-11-30（Asia/Taipei）。在組成新驗證集、擬合本輪模型及計分前寫定。

修訂 1（資料組合後、計分前）：第一次使用所有寬鬆曲名候選做排除，留出的資料欠缺至少一類，因此停止。音訊指紋相符時以其直接確認舊錄音，保留全部相符候選。只有無法由指紋確認的舊錄音才使用曲名和曲長的保守排除。當時尚未擬合兩個模型或讀取凍結的評估標籤，判定規則沿用原登記。

## 比較

以原 train 的 7,678 首及第 9 輪匿名訓練歌手群擬合兩個 CPU 模型。對照為第 17 輪的 W4，候選為同一個 W4 加 tempo、loudness、duration。固定詞袋、音訊、補值與縮放流程、logistic regression `C=4` 和歌手等權重。兩個模型共用外部驗證歌曲。舊 valid/test 只提供曲名、長度與數值音訊指紋作為排除重疊的依據。

## 資料與重疊

- 八類沿用原題。曲風、前 24 維音色與三欄 metadata 取自 [MSD 作者的公開原始檔](http://labrosa.ee.columbia.edu/millionsong/blog/11-2-28-deriving-genre-dataset)。後 124 維取 [TU Wien Marsyas](https://www.ifs.tuwien.ac.at/mir/msd/download.html)，歌詞取 [musiXmatch 公開詞袋](https://zenodo.org/records/4965322)，用 MSD track ID 對合。歌詞詞袋轉為原題的有出現詞集合。公開標註以歌手為基礎，因此本輪是相同標註任務下的未見歌手／錄音確認。
- 以既有三個 split 的 Marsyas 後 124 維（每欄七位有效數字）和 MSD catalog 對合。對無指紋匹配的錄音，用本機 `track_metadata.db` 按曲名和長度比對，保留所有可能對應。一般曲名用 Unicode 正規化、casefold 及標點／空白切詞，長度差至多兩秒。科學記號的單筆曲名改用原字串的數字格式與 0.01 秒曲長核對。原始前 24 維和數值 metadata 則用來交叉核對來源相容性。
- 排除與既有任一 split 有共同 artist ID、MusicBrainz artist ID、正規化歌手名、track ID、song ID、SecondHandSongs work ID 或 [MSD duplicate group](http://labrosa.ee.columbia.edu/millionsong/blog/11-3-15-921810-song-dataset-duplicates) 的候選。已有歌曲的去重結果須再按這些欄位核對為零重疊。新資料內同錄音群保留按 track ID 排序的第一首。
- 使用具備兩個音訊區塊、metadata、歌詞及可對照身分的全部合格歌曲。凍結後以歌曲為單位計分，標籤不供擬合或調參。輸出只保留樣本計數、彙總成績、差值與來源雜湊。

## 判讀

主要指標為逐首 accuracy 的配對差，以歌手叢集重抽 10,000 次估計 95% 區間，固定種子 15。另報 balanced accuracy、macro-F1、各類召回、歌曲與歌手數。獨立確認的條件是 accuracy 點估計增加至少 1.0 個百分點、其配對區間下界大於 0、balanced accuracy 降幅至多 0.5 個百分點。在固定候選上執行一次，保留全部預登記結果。
