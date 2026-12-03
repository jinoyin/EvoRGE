# Third-party sources and distribution status

| Component | Source and status |
| --- | --- |
| KG-ICL | The backbone is from [KG-ICL](https://github.com/nju-websoft/KG-ICL). Its GPL-3.0 license is preserved in `backbones/kgicl/LICENSE`. |
| MOTIF | The backbone and pretrained checkpoint come from the local experiment copy of [MOTIF](https://github.com/HxyScotthuang/MOTIF). The public repository and local copy have no identified license for redistributing the MOTIF-specific code and weights. Confirm redistribution permission before including them in a public repository. |
| TRIX | The backbone comes from the local experiment copy of [TRIX](https://github.com/yuchengz99/TRIX). This experiment uses `model_epoch_4.pth`. The upstream repository lists `entity_prediction.pth`. No redistribution license was identified for the TRIX-specific code or this checkpoint. Confirm redistribution permission before including them in a public repository. |
| ULTRA | The backbone is from [ULTRA](https://github.com/DeepGraphLearning/ULTRA). Its MIT license is preserved in `backbones/ultra/LICENSE`. |
| NL, FB and WK data | Cite Lee, Chung and Whang, *InGram: Inductive Knowledge Graph Embedding via Relation Graphs* (ICML 2023). The [InGram repository](https://github.com/bdi-lab/InGram) lists [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for the data. Keep the attribution and license terms with these splits and their derived caches. EvoRGE maps the split filenames to the backbone layout and packages the aligned KG-ICL caches. |
| KG-ICL overlap diagnostic | The six compressed training splits in `data/kgicl_pretraining/` are from the original KG-ICL dataset collection. They reproduce the diagnostic subset of queries excluding known pretraining triples. They retain their original dataset distribution terms. |
| Local inductive data | The local experiment copies of the DB2WD, DB2YG, WD2DB and Wikidata domain splits are retained for reproduction. Confirm the provenance and redistribution conditions of these splits and the derived KG-ICL caches before publication. |

EvoRGE release preparation modifies the four experiment entry points, selects their main CMA-ES configuration, and updates data and dependency paths to use the bundled layout.
