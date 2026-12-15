#!/bin/sh
set -e

DOMAIN="vocareapi.tech"
WWW_DOMAIN="www.vocareapi.tech"
EMAIL="admin@vocareapi.tech"

if [ ! -f .env ]; then
    cp .env.example .env
    echo "File .env dibuat dari .env.example. Pastikan OPENAI_API_KEY sudah diisi di .env."
fi

echo "1/3 Menjalankan Docker Compose (db, backend, nginx)..."
docker compose up -d --build

echo "2/3 Menerbitkan sertifikat SSL Let's Encrypt untuk $DOMAIN..."
docker compose --profile ssl run --rm certbot certonly \
    --webroot -w /var/www/certbot \
    -d "$DOMAIN" -d "$WWW_DOMAIN" \
    --email "$EMAIL" --agree-tos --no-eff-email --non-interactive --keep-until-expiring

echo "3/3 Restart Nginx untuk mengaktifkan HTTPS..."
docker compose restart nginx

echo "Selesai! Aplikasi siap diakses di https://$DOMAIN/apidocs"
