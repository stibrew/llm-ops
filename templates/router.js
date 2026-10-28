// SPDX-License-Identifier: GPL-3.0-or-later
// Route OpenAI-style requests by the "model" field of the JSON body.
// nginx can't match on the body, so this reads it and redirects to /_route/<model>,
// which nginx.conf maps to that model's upstream (unknown models get a 404 there).
function route(r) {
    var model;
    try {
        model = JSON.parse(r.requestText || '{}').model;
    } catch (e) {}
    if (!model) {
        r.headersOut['Content-Type'] = 'application/json';
        r.return(400, JSON.stringify({error: {message: 'request body must be JSON with a "model" field'}}));
        return;
    }
    r.internalRedirect('/_route/' + encodeURIComponent(model));
}

export default {route};
