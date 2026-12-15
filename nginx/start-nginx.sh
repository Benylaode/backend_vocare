#!/bin/sh
set -e

if [ -f /etc/letsencrypt/live/vocareapi.tech/fullchain.pem ]; then
    echo "SSL certificate found, enabling HTTPS config for vocareapi.tech..."
    cp /etc/nginx/templates-vocare/https.conf /etc/nginx/conf.d/default.conf
else
    echo "No SSL certificate yet, starting HTTP config for vocareapi.tech..."
    cp /etc/nginx/templates-vocare/default.conf /etc/nginx/conf.d/default.conf
fi

exec nginx -g "daemon off;"
