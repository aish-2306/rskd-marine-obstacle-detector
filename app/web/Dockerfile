FROM nginx:1.27-alpine

COPY app/web/index.html /usr/share/nginx/html/index.html
COPY app/web/style.css /usr/share/nginx/html/style.css
COPY app/web/app.js /usr/share/nginx/html/app.js
COPY samples /usr/share/nginx/html/samples

EXPOSE 80
