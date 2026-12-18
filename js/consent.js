/* =====================================================================
   Cookie consent for Microsoft Clarity.
   Umami is cookieless and always runs. Clarity (session recordings,
   heatmaps) sets cookies, so it only loads after the visitor accepts.
   The choice is kept in localStorage; "Cookie settings" in the footer
   reopens the banner.
   Loaded synchronously in <head> so window.clarity exists early for
   visitors who already accepted.
   ===================================================================== */
(function () {
    var KEY = 'ppmmcc-consent';
    var CLARITY_ID = 'zs2v01wd0i';
    var loaded = false;

    function getChoice() {
        try { return localStorage.getItem(KEY); } catch (e) { return null; }
    }
    function setChoice(v) {
        try { localStorage.setItem(KEY, v); } catch (e) { /* private mode */ }
    }

    function loadClarity() {
        if (loaded) return;
        loaded = true;
        (function (c, l, a, r, i, t, y) {
            c[a] = c[a] || function () { (c[a].q = c[a].q || []).push(arguments); };
            t = l.createElement(r); t.async = 1; t.src = 'https://www.clarity.ms/tag/' + i;
            y = l.getElementsByTagName(r)[0]; y.parentNode.insertBefore(t, y);
        })(window, document, 'clarity', 'script', CLARITY_ID);
        window.clarity('consentv2', { ad_Storage: 'denied', analytics_Storage: 'granted' });
    }

    if (getChoice() === 'granted') loadClarity();

    function hideBanner() {
        var b = document.getElementById('consent-banner');
        if (b) b.remove();
    }

    function showBanner() {
        if (document.getElementById('consent-banner')) return;
        var b = document.createElement('div');
        b.id = 'consent-banner';
        b.className = 'consent-banner';
        b.setAttribute('role', 'dialog');
        b.setAttribute('aria-live', 'polite');
        b.setAttribute('aria-label', 'Cookie consent');
        b.innerHTML =
            '<p class="consent-text">This site uses Microsoft Clarity cookies to see how visitors ' +
            'use each page (clicks, scrolling, anonymized session replays). ' +
            '<a href="https://privacy.microsoft.com/privacystatement" target="_blank" rel="noopener noreferrer">Microsoft privacy statement ↗</a></p>' +
            '<div class="consent-actions">' +
            '<button type="button" class="btn" data-consent="denied"><span>Decline</span></button>' +
            '<button type="button" class="btn btn-primary" data-consent="granted"><span>Accept</span></button>' +
            '</div>';
        b.addEventListener('click', function (e) {
            var btn = e.target.closest('[data-consent]');
            if (!btn) return;
            var v = btn.getAttribute('data-consent');
            var was = getChoice();
            setChoice(v);
            hideBanner();
            if (v === 'granted') {
                loadClarity();
            } else if (was === 'granted' && window.clarity) {
                // Withdrawn: tell Clarity to stop and clear its cookies.
                window.clarity('consentv2', { ad_Storage: 'denied', analytics_Storage: 'denied' });
                window.clarity('consent', false);
            }
        });
        document.body.appendChild(b);
    }

    function addSettingsLink() {
        var base = document.querySelector('.footer-base');
        if (!base || base.querySelector('.consent-settings')) return;
        var btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'consent-settings';
        btn.textContent = 'Cookie settings';
        btn.addEventListener('click', showBanner);
        base.appendChild(btn);
    }

    function init() {
        addSettingsLink();
        if (!getChoice()) showBanner();
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
