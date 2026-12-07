# mikan-router: static binary on a distroless base, running as a non-root user.
#   docker build -t mikan-router router/
#   docker run -p 8080:8080 -v $PWD/router.json:/etc/mikan/router.json:ro mikan-router
FROM golang:1.26 AS build
WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download
COPY . .
ARG VERSION=dev
RUN CGO_ENABLED=0 go build -trimpath -ldflags "-s -w -X main.version=${VERSION}" -o /out/mikan-router ./cmd/mikan-router && mkdir /out/data

FROM gcr.io/distroless/static-debian12:nonroot
COPY --from=build /out/mikan-router /usr/local/bin/mikan-router
# a writable place for the shadow log (shadow.log_path)
COPY --from=build --chown=nonroot:nonroot /out/data /var/lib/mikan
ENV MIKAN_ROUTER_CONFIG=/etc/mikan/router.json
EXPOSE 8080
USER nonroot:nonroot
ENTRYPOINT ["/usr/local/bin/mikan-router"]
