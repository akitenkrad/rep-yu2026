# Official WebShop server (princeton-nlp/WebShop) with the full product catalogue.
FROM eclipse-temurin:11-jdk AS java
# The full (non-slim) image already ships git, gcc and curl; Debian 11's security archive
# no longer serves the packages that apt would need for OpenJDK 11.
FROM python:3.8-bullseye
COPY --from=java /opt/java/openjdk /opt/java
ENV JAVA_HOME=/opt/java PATH=/opt/java/bin:$PATH
WORKDIR /webshop
COPY requirements.txt /tmp/
# pyjnius 1.4.2 does not compile with Cython 3, which an isolated build would pull in.
RUN pip install --no-cache-dir "Cython==0.29.36" "setuptools<66" wheel \
 && pip install --no-cache-dir --no-build-isolation pyjnius==1.4.2
RUN pip install --no-cache-dir -r /tmp/requirements.txt
# numpy: the version in the official requirements_arm.txt. Pyserini imports the others at module load even though WebShop only uses its Lucene searcher.
RUN pip install --no-cache-dir numpy==1.24.4 "typing_extensions<4.6" faiss-cpu==1.7.2 onnxruntime==1.10.0 sentencepiece==0.1.99 \
 && pip install --no-cache-dir --no-deps pyserini==0.17.0 \
 && pip install --no-cache-dir --no-deps https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.3.0/en_core_web_sm-3.3.0.tar.gz
COPY server.patch.py /tmp/
RUN git init -q . && git remote add origin https://github.com/princeton-nlp/WebShop \
 && git fetch -q --depth 1 origin 64fa2a5c15c7daa698b9ac93f5bb5437b634c9bd && git checkout -q FETCH_HEAD \
 && python /tmp/server.patch.py /webshop
RUN python -c "from pyserini.search.lucene import LuceneSearcher; import spacy; spacy.load('en_core_web_sm'); import web_agent_site.app; print('imports ok')"
EXPOSE 3000
CMD ["python", "-m", "web_agent_site.app"]
