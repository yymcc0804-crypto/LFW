"""Fetch DOI registries and retain full responses as provenance for the bibliography."""
import concurrent.futures
import difflib
import json
import re
import time
from urllib.error import HTTPError
import urllib.parse
import urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"audit/references"
OUT.mkdir(parents=True,exist_ok=True)
def get(url):
    request=urllib.request.Request(url,headers={"User-Agent":"A07-Course-Project/1.0 (academic bibliography audit)"})
    for delay in (3,12,30,60,None):
        try:
            with urllib.request.urlopen(request,timeout=30) as r:return json.load(r)
        except HTTPError as error:
            if error.code not in (429,502,503,504) or delay is None:raise
            time.sleep(delay)
def clean(s):return re.sub(r"[^a-z0-9]","",s.lower())
def lookup(item):
    i,title=item
    store=OUT/f"{i}.json"
    if not store.exists():
        args=dict(rows=5,**{"query.bibliographic":title})
        result=get("https://api.crossref.org/works?"+urllib.parse.urlencode(args))
        store.write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
    candidates=json.loads(store.read_text(encoding="utf-8"))["message"]["items"]
    def sim(x):return difflib.SequenceMatcher(None,clean(title),clean(x.get("title",[""])[0])).ratio()
    best=max(candidates,key=sim)
    return dict(number=i,query=title,similarity=round(sim(best),3),doi=best["DOI"],title=best["title"][0],authors=[x.get("family","")+" "+x.get("given","") for x in best.get("author",[])],publisher=best.get("publisher",""),venue=best.get("container-title",[]),year=best["issued"]["date-parts"][0][0],pages=best.get("page",best.get("article-number","")),volume=best.get("volume",""),issue=best.get("issue",""))
def main():
    titles=["ArcFace: Additive angular margin loss for deep face recognition","FaceNet: A unified embedding for face recognition and clustering","Deep residual learning for image recognition","Adversarially learning occlusions by backpropagation for face recognition","Attention-mechanism-based models for unconstrained face recognition with mask occlusion","Masked face recognition system based on attention mechanism","Effective Attention-Based Mechanism for Masked Face Recognition","A novel facial recognition technique with focusing on masked faces","Recovery-based occluded face recognition by identity-guided inpainting","ULN: An efficient face recognition method for person wearing a mask","Occlusion aware facial expression recognition using CNN with attention mechanism","Hybrid attention network and center-guided non-maximum suppression for occluded face detection","A new occluded face recognition framework with combination of both deocclusion and feature filtering methods","A deep feature-level fusion model for masked face identity recommendation system","Inclusive Review on Advances in Masked Human Face Recognition Technologies","FaceMask: A New Image Dataset for the Automated Identification of People Wearing Masks in the Wild"]
    recent=json.loads((ROOT/"configs/recent_references.json").read_text(encoding="utf-8"))
    titles.extend(x["title"] for x in recent)
    ids=[(i+1,s) for i,s in enumerate(titles)]
    results=[]
    for item in ids:
        results.append(lookup(item))
        time.sleep(1)
    # For recent preprints without an exact journal or conference DOI, consult DataCite directly.
    for i,old in enumerate(recent,16):
        if results[i]["similarity"]>=.97:continue
        link=old["metadata_source"]
        if "arxiv.org/abs/" not in link:continue
        identifier=link.split("/")[-1]
        data=get("https://api.datacite.org/dois/10.48550/arxiv."+identifier)
        (OUT/f"{i+1}_datacite.json").write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
        a=data["data"]["attributes"];title=a["titles"][0]["title"]
        assert difflib.SequenceMatcher(None,clean(title),clean(old["title"])).ratio()>.97
        results[i]=dict(number=i+1,query=old["title"],title=title,similarity=1.,doi=a["doi"],authors=[x["name"] for x in a["creators"]],publisher=a["publisher"],venue=["arXiv"],year=int(a["publicationYear"]),pages=identifier,volume="",issue="")
    (OUT/"verified.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    print([(r["number"],r["similarity"],r["year"],r["doi"]) for r in results])
if __name__=="__main__":main()
