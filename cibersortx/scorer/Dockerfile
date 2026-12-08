FROM bioconductor/bioconductor_docker@sha256:1aeac2b44984be327b65d252ac4bc31ad9d2ed24d6fd9b235c40dfa2b6b53081
ADD https://codeload.github.com/rcastelo/GSVA/tar.gz/3a6b337ab9b160af7ac64c5caa6166962172e0d5 /tmp/GSVA-source.tar.gz
RUN echo "356f622ea186f660ba7c191261281d5691bad15056e84964481e7965c6390325  /tmp/GSVA-source.tar.gz" | sha256sum -c - \
 && mkdir /tmp/gsva-src && tar -xzf /tmp/GSVA-source.tar.gz -C /tmp/gsva-src --strip-components=1 \
 && Rscript -e 'p <- read.dcf("/tmp/gsva-src/DESCRIPTION")[1,"Imports"]; pk <- trimws(sub(" *\\(.*", "", strsplit(p,",")[[1]])); BiocManager::install(setdiff(pk,rownames(installed.packages())),ask=FALSE,update=FALSE)' \
 && R CMD INSTALL /tmp/gsva-src \
 && Rscript -e 'stopifnot(as.character(packageVersion("GSVA"))=="1.47.3")'
COPY score.R /opt/score.R
RUN Rscript /opt/score.R --smoke
ENTRYPOINT ["Rscript", "/opt/score.R"]
