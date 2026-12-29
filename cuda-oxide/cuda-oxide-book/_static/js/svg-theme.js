/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Syncs book SVG diagrams with pydata_sphinx_theme's light/dark toggle across
 * all browsers (Firefox, Chrome, Safari), SPA navigation, and lightbox zoom.
 *
 * Each SVG defines `:root, svg, svg[data-theme="light"]`,
 * `@media (prefers-color-scheme: dark) { :root, svg:not([data-theme="light"]) }`,
 * and `svg[data-theme="dark"]` so it works standalone AND follows explicit
 * theme selection in the Sphinx navbar.
 */
(function () {
    'use strict';

    var rawCache = new Map();
    var blobCache = new Map();

    function currentTheme() {
        var t = document.documentElement.getAttribute('data-theme');
        if (t === 'dark' || t === 'light') return t;
        return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
    }

    function themedSvgText(svgText, theme) {
        return svgText.replace(/<svg\b([^>]*)>/i, function (_full, attrs) {
            var cleaned = attrs.replace(/\s+data-theme="[^"]*"/gi, '');
            return '<svg data-theme="' + theme + '"' + cleaned + '>';
        });
    }

    function getBlobUrl(origUrl, theme) {
        var key = origUrl + '#' + theme;
        if (blobCache.has(key)) {
            return Promise.resolve(blobCache.get(key));
        }
        var rawPromise = rawCache.has(origUrl)
            ? Promise.resolve(rawCache.get(origUrl))
            : fetch(origUrl).then(function (r) {
                  if (!r.ok) throw new Error('svg fetch failed');
                  return r.text();
              }).then(function (txt) {
                  rawCache.set(origUrl, txt);
                  return txt;
              });

        return rawPromise.then(function (txt) {
            var themed = themedSvgText(txt, theme);
            var blob = new Blob([themed], { type: 'image/svg+xml;charset=utf-8' });
            var blobUrl = URL.createObjectURL(blob);
            blobCache.set(key, blobUrl);
            return blobUrl;
        });
    }

    function syncAllSvgs() {
        var theme = currentTheme();
        var imgs = document.querySelectorAll('.bd-article-container img, .bd-content img, article img, .figure img');
        imgs.forEach(function (img) {
            if (img.classList.contains('logo__image')) return;
            var orig = img.dataset.origSvgSrc;
            if (!orig) {
                var src = img.getAttribute('src') || '';
                if (!/\.svg(\?.*)?$/i.test(src)) return;
                orig = new URL(src, location.href).href;
                img.dataset.origSvgSrc = orig;
            }
            if (img.dataset.appliedTheme === theme) return;
            img.dataset.appliedTheme = theme;
            getBlobUrl(orig, theme).then(function (blobUrl) {
                if (img.dataset.appliedTheme === theme) {
                    img.src = blobUrl;
                }
            }).catch(function () {});
        });
    }

    document.addEventListener('DOMContentLoaded', function () {
        syncAllSvgs();
        var obs = new MutationObserver(function (mutations) {
            for (var i = 0; i < mutations.length; i++) {
                if (mutations[i].attributeName === 'data-theme') {
                    syncAllSvgs();
                    break;
                }
            }
        });
        obs.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    });

    document.addEventListener('spa:navigate', function () {
        requestAnimationFrame(syncAllSvgs);
    });
})();
