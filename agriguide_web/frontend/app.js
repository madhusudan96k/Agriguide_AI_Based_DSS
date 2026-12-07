(() => {
  const $ = (id) => document.getElementById(id);
  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };
  const pretty = (value) => String(value).replace("___", " - ").replace(/_/g, " ");

  async function request(url, options) {
    const response = await fetch(url, options);
    let payload = {};
    try { payload = await response.json(); } catch {}
    if (!response.ok) throw new Error(payload.detail || "Request failed. Please try again.");
    return payload;
  }

  let coords = null;
  const photo = $("img");
  const drop = $("drop");
  function preview(file) {
    if (!file) return;
    const image = new Image();
    image.src = URL.createObjectURL(file);
    image.alt = "Selected leaf photo";
    drop.replaceChildren(image);
  }
  photo.onchange = () => preview(photo.files[0]);
  drop.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files[0];
    if (!file) return;
    const transfer = new DataTransfer();
    transfer.items.add(file);
    photo.files = transfer.files;
    preview(file);
  });
  $("locBtn").onclick = () => {
    const message = $("locMsg");
    if (!navigator.geolocation) {
      message.textContent = "Location sharing is unavailable. Enter weather yourself or skip it.";
      return;
    }
    message.textContent = "Finding your location...";
    navigator.geolocation.getCurrentPosition((position) => {
      coords = { lat: position.coords.latitude, lon: position.coords.longitude };
      message.textContent = "Location saved. Weather will be looked up automatically.";
    }, () => {
      coords = null;
      message.textContent = "Location was blocked. Allow it or choose another weather option.";
    }, { timeout: 12000 });
  };

  function renderDisease(result) {
    const output = $("out");
    output.replaceChildren();
    output.appendChild(el("h2", "", result.disease ? pretty(result.prediction) : pretty(`${result.crop}___Healthy leaf`)));
    const percent = Math.round(result.confidence * 100);
    output.appendChild(el("p", "hint", `Confidence ${percent}%`));
    const bar = el("div", "bar");
    bar.setAttribute("role", "img");
    bar.setAttribute("aria-label", `Confidence ${percent}%`);
    bar.appendChild(document.createElement("i")).style.width = `${percent}%`;
    output.appendChild(bar);
    if (result.risk_level) {
      const risk = el("p");
      risk.append("Spread risk: ");
      risk.appendChild(el("span", `lvl ${result.risk_level}`, result.risk_level));
      output.appendChild(risk);
    }
    output.appendChild(el("div", `alert${result.status === "uncertain" ? " warn" : ""}`, result.alert));
    const details = el("dl");
    const add = (key, value) => details.append(el("dt", "", key), el("dd", "", value));
    if (result.weather) {
      add("Weather used", `${result.weather.temp_mean} °C, ${result.weather.rh_mean}% humidity, ${result.weather.rain_7d} mm rain (${result.weather.source})`);
      if (result.weather_risk != null) add("Weather favours disease", `${Math.round(result.weather_risk * 100)}%`);
    }
    if (result.severity) add("Lesion area (experimental)", `${result.severity.label} (${Math.round(result.severity.fraction * 100)}% of leaf colour)`);
    output.appendChild(details);
    output.appendChild(el("h3", "", "Other possibilities"));
    const alternatives = el("ul", "top");
    (result.top_k || []).forEach(([name, probability]) => {
      const item = el("li");
      item.append(el("span", "", pretty(name)), el("span", "", `${Math.round(probability * 100)}%`));
      alternatives.appendChild(item);
    });
    output.appendChild(alternatives);
    if (result.guideline) {
      output.append(el("h3", "", "What the guidelines say"), el("p", "", result.guideline.summary), el("p", "hint", `Source: ${result.guideline.source}`));
    } else if (result.disease) {
      output.appendChild(el("p", "note", "No verified treatment guideline has been added for this disease yet. Ask your local Krishi Vigyan Kendra or agriculture officer before spraying."));
    }
    output.appendChild(el("p", "note", "AgriGuide supports your decision. It does not replace an expert."));
  }

  $("f").onsubmit = async (event) => {
    event.preventDefault();
    $("err").textContent = "";
    if (!photo.files[0]) { $("err").textContent = "Choose a leaf photo first."; return; }
    const form = new FormData();
    form.append("image", photo.files[0]);
    form.append("crop", $("crop").value);
    const mode = document.querySelector("[name=wm]:checked").value;
    if (mode === "man") {
      const values = [$("temp").value, $("rh").value, $("rain").value];
      if (values.some((value) => value === "")) { $("err").textContent = "Fill in temperature, humidity and rain, or choose Skip."; return; }
      ["temp", "rh", "rain"].forEach((key, index) => form.append(key, values[index]));
    }
    if (mode === "loc") {
      if (!coords) { $("err").textContent = "Tap Share my location first, or choose another weather option."; return; }
      form.append("lat", coords.lat);
      form.append("lon", coords.lon);
    }
    const button = $("go");
    button.disabled = true;
    button.textContent = "Checking...";
    try { renderDisease(await request("/api/m3/predict", { method: "POST", body: form })); }
    catch (error) { $("err").textContent = error.message; }
    finally { button.disabled = false; button.textContent = "Check this leaf"; }
  };

  async function fillCropWeather(url) {
    const status = $("cropWeatherStatus"); status.textContent = "Getting weather...";
    const buttons = [$("cropWeatherCurrent"), $("cropWeatherSearch")]; buttons.forEach((button) => { button.disabled = true; });
    try {
      const weather = await request(url);
      $("temperature").value = weather.temperature;
      $("humidity").value = weather.humidity;
      $("rainfall").value = weather.rainfall;
      status.textContent = `Filled from ${weather.source} for ${weather.place}: ${weather.rainfall_period} precipitation. You can edit these values.`;
    } catch (error) { status.textContent = error.message; }
    finally { buttons.forEach((button) => { button.disabled = false; }); }
  }
  $("cropWeatherCurrent").onclick = () => {
    const status = $("cropWeatherStatus");
    if (!navigator.geolocation) { status.textContent = "Location is unavailable in this browser. Enter a city or type the weather values."; return; }
    status.textContent = "Finding your location...";
    navigator.geolocation.getCurrentPosition((position) => {
      fillCropWeather(`/api/m1/weather/current?latitude=${encodeURIComponent(position.coords.latitude)}&longitude=${encodeURIComponent(position.coords.longitude)}`);
    }, () => { status.textContent = "Location permission was not available. Enter a city or type the weather values."; }, { timeout: 12000 });
  };
  $("cropWeatherSearch").onclick = () => {
    const place = $("cropWeatherPlace").value.trim();
    if (!place) { $("cropWeatherStatus").textContent = "Enter a city or district first."; return; }
    fillCropWeather(`/api/m1/weather/location?location=${encodeURIComponent(place)}`);
  };

  $("cropForm").onsubmit = async (event) => {
    event.preventDefault();
    $("cropErr").textContent = "";
    $("cropResults").replaceChildren();
    const button = event.currentTarget.querySelector("button[type=submit]");
    button.disabled = true;
    try {
      const result = await request("/api/m1/recommend", { method: "POST", body: new FormData(event.currentTarget) });
      if (result.warnings.length) $("cropResults").appendChild(el("p", "alert warn", result.warnings.join(" ")));
      result.recommendations.forEach((crop) => {
        const card = el("article", "cropResult");
        card.append(el("h3", "", crop.crop.toUpperCase()), el("p", "hint", `Match score ${Math.round(crop.match_score * 100)}%`));
        crop.details.forEach((item) => card.appendChild(el("p", "quiet", `${item.feature}: ${item.status} (usual range ${item.usual_range.join("–")})`)));
        const varieties = crop.varieties.map((item) => item.variety).filter(Boolean).join(", ") || "No varieties added yet.";
        card.appendChild(el("p", "quiet", `Varieties: ${varieties}`));
        $("cropResults").appendChild(card);
      });
      $("cropResults").appendChild(el("p", "note", result.note));
    } catch (error) { $("cropErr").textContent = error.message; }
    finally { button.disabled = false; }
  };

  const postJson = (url, data) => request(url, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
  });
  const fillSelect = (select, values) => {
    select.replaceChildren(...values.map((value) => {
      const option = document.createElement("option"); option.value = value; option.textContent = pretty(value); return option;
    }));
  };

  request("/api/m2/options").then((options) => {
    fillSelect($("m2crop"), options.crops); fillSelect($("m2soil"), options.soil_types);
    $("m2").dataset.model = options.et0_model;
  }).catch((error) => { $("fertilizerErr").textContent = error.message; $("et0Err").textContent = error.message; });

  async function loadM2Weather(url) {
    const status = $("m2WeatherStatus"); status.textContent = "Getting current weather and today's forecast...";
    const buttons = [$("m2WeatherCurrent"), $("m2WeatherSearch"), $("et0WeatherCurrent"), $("et0WeatherSearch")];
    buttons.forEach((button) => { button.disabled = true; });
    try {
      const weather = await request(url);
      $("m2temp").value = weather.temperature;
      $("m2humidity").value = weather.humidity;
      $("et0date").value = weather.date;
      $("et0lat").value = weather.latitude;
      $("et0tmax").value = weather.tmax;
      $("et0tmin").value = weather.tmin;
      $("et0rain").value = weather.rainfall;
      const message = `Filled Model 2 weather for ${weather.place} from ${weather.source}. ET0 rainfall is today's daily forecast, not an annual total.`;
      status.textContent = message;
      $("et0WeatherStatus").textContent = message;
    } catch (error) {
      status.textContent = error.message;
      $("et0WeatherStatus").textContent = error.message;
    } finally { buttons.forEach((button) => { button.disabled = false; }); }
  }
  function loadM2WeatherFromLocation() {
    const status = $("m2WeatherStatus"); status.textContent = "Finding your location...";
    if (!window.isSecureContext || !navigator.geolocation) {
      status.textContent = "This page cannot access device location. Open it at http://localhost:8000 or use the city search below.";
      $("et0WeatherStatus").textContent = status.textContent;
      return;
    }
    navigator.geolocation.getCurrentPosition((position) => {
      loadM2Weather(`/api/m1/weather/current?latitude=${encodeURIComponent(position.coords.latitude)}&longitude=${encodeURIComponent(position.coords.longitude)}`);
    }, (error) => {
      const detail = error.code === 1 ? "Allow location access for this site in your browser settings."
        : error.code === 3 ? "Location lookup timed out. Try again or search for a city."
          : "Your device could not determine its location. Try again or search for a city.";
      status.textContent = detail; $("et0WeatherStatus").textContent = detail;
    }, { enableHighAccuracy: false, timeout: 30000, maximumAge: 60000 });
  }
  $("m2WeatherCurrent").onclick = loadM2WeatherFromLocation;
  $("et0WeatherCurrent").onclick = loadM2WeatherFromLocation;
  $("m2WeatherSearch").onclick = $("et0WeatherSearch").onclick = () => {
    const place = $("m2WeatherPlace").value.trim() || $("et0WeatherPlace").value.trim();
    if (!place) { $("m2WeatherStatus").textContent = "Enter a city or district first."; return; }
    $("m2WeatherPlace").value = place; $("et0WeatherPlace").value = place;
    loadM2Weather(`/api/m1/weather/location?location=${encodeURIComponent(place)}`);
  };

  $("fertilizerForm").onsubmit = async (event) => {
    event.preventDefault(); $("fertilizerErr").textContent = ""; $("fertilizerResult").replaceChildren();
    const value = (id) => Number($(id).value);
    const payload = { temperature: value("m2temp"), humidity: value("m2humidity"), moisture: value("m2moisture"),
      soil_type: $("m2soil").value, crop_type: $("m2crop").value,
      nitrogen: value("m2n"), phosphorus: value("m2p"), potassium: value("m2k") };
    const button = event.currentTarget.querySelector("button[type=submit]"); button.disabled = true;
    try {
      const result = await postJson("/api/m2/fertilizer", payload);
      const box = el("div", "successBox"); box.append(el("h3", "", pretty(result.fertilizer)));
      if (result.confidence !== null) box.append(el("p", "quiet", `Model confidence: ${Math.round(result.confidence * 100)}%`));
      box.append(el("p", "quiet", result.note)); $("fertilizerResult").append(box);
    } catch (error) { $("fertilizerErr").textContent = error.message; }
    finally { button.disabled = false; }
  };

  $("et0date").value = new Date().toISOString().slice(0, 10);
  $("et0Form").onsubmit = async (event) => {
    event.preventDefault(); $("et0Err").textContent = ""; $("et0Result").replaceChildren();
    const n = (id) => Number($(id).value);
    const payload = { date: $("et0date").value, latitude: n("et0lat"), tmax: n("et0tmax"), tmin: n("et0tmin"), rain: n("et0rain") };
    if (payload.tmin > payload.tmax) { $("et0Err").textContent = "Minimum temperature must not exceed maximum temperature."; return; }
    const button = event.currentTarget.querySelector("button[type=submit]"); button.disabled = true;
    try {
      const result = await postJson("/api/m2/et0", payload);
      $("et0Result").append(el("div", "successBox", `Estimated ET0: ${result.et0_mm_day} mm/day (${result.model}). ${result.note}`));
    } catch (error) { $("et0Err").textContent = error.message; }
    finally { button.disabled = false; }
  };

  let yieldOptions = null;
  function buildYieldFields() {
    const categories = $("m4Categories"), numbers = $("m4Numbers"); categories.replaceChildren(); numbers.replaceChildren();
    const crop = $("m4crop").value;
    for (const key of yieldOptions.categorical) {
      if (key === "crop") continue;
      const label = el("label", "", pretty(key)); label.htmlFor = `yield-${key}`;
      const select = document.createElement("select"); select.id = `yield-${key}`; select.name = key;
      fillSelect(select, yieldOptions.categories[key] || []);
      const unknown = document.createElement("option"); unknown.value = ""; unknown.textContent = "Not provided"; unknown.selected = true;
      select.prepend(unknown);
      const wrap = el("div"); wrap.append(label, select); categories.append(wrap);
    }
    for (const key of yieldOptions.numeric) {
      const label = el("label", "", pretty(key)); label.htmlFor = `yield-${key}`;
      let input;
      if (key === "irrigation_available") {
        input = document.createElement("select");
        [["", "Use model default"], ["true", "Yes"], ["false", "No"]].forEach(([v, t]) => { const o = document.createElement("option"); o.value = v; o.textContent = t; input.append(o); });
      } else {
        input = document.createElement("input"); input.type = "number"; input.step = "any";
        const defaultValue = yieldOptions.defaults[crop]?.[key];
        if (defaultValue !== undefined && defaultValue !== null && Number.isFinite(Number(defaultValue))) input.placeholder = `Model default: ${defaultValue}`;
      }
      input.id = `yield-${key}`; input.name = key;
      const wrap = el("div"); wrap.append(label, input); numbers.append(wrap);
    }
  }
  request("/api/m4/options").then((options) => {
    yieldOptions = options; fillSelect($("m4crop"), options.categories.crop || []);
    $("m4DataNote").hidden = !options.is_synthetic;
    $("m4crop").addEventListener("change", buildYieldFields); buildYieldFields();
  }).catch((error) => { $("yieldErr").textContent = error.message; });

  $("yieldForm").onsubmit = async (event) => {
    event.preventDefault(); $("yieldErr").textContent = ""; $("yieldResult").replaceChildren();
    const payload = { crop: $("m4crop").value, area_ha: Number($("m4area").value) * 0.404685642,
      truck_capacity_q: Number($("m4truck").value), truck_rate_per_km: Number($("m4rate").value),
      market_fee_pct: Number($("m4fee").value), handling_cost_per_q: Number($("m4handling").value) };
    for (const key of (yieldOptions?.categorical || [])) if (key !== "crop") payload[key] = $(`yield-${key}`)?.value || "";
    for (const key of (yieldOptions?.numeric || [])) {
      const value = $(`yield-${key}`)?.value;
      payload[key] = key === "irrigation_available" ? (value === "" ? null : value === "true") : (value === "" ? null : Number(value));
    }
    const button = event.currentTarget.querySelector("button[type=submit]"); button.disabled = true;
    try {
      const result = await postJson("/api/m4/estimate", payload);
      const box = el("div", "successBox");
      box.append(el("h2", "", `Estimated yield: ${result.yield_q_per_ha.toFixed(1)} quintal/ha`),
        el("p", "", `Estimated harvest: ${result.production_q.toFixed(1)} quintal (${(Number($("m4area").value)).toFixed(2)} acres).`));
      if (result.yield_low !== undefined) box.append(el("p", "", `Estimated harvest range: ${result.production_low.toFixed(1)}–${result.production_high.toFixed(1)} quintal.`));
      box.append(el("p", "quiet", result.best_market_summary));
      if (result.is_synthetic || result.market_prices_demo) box.append(el("p", "note", "Demo only: yield training data is synthetic and market prices are demo values."));
      const table = document.createElement("table"); table.className = "marketTable";
      const headers = ["Market", "Price/q", "Distance", "Transport", "Other costs", "Estimated net return"];
      const head = document.createElement("tr"); headers.forEach((text) => head.append(el("th", "", text))); table.append(head);
      result.markets.forEach((market) => { const row = document.createElement("tr");
        [market.market, `₹${market.price_per_quintal.toFixed(0)}`, `${market.distance_km} km`, `₹${market.transport_cost.toFixed(0)}`, `₹${market.other_costs.toFixed(0)}`, `₹${market.net_return.toFixed(0)}`].forEach((text) => row.append(el("td", "", text)));
        table.append(row); });
      box.append(table, el("p", "note", `The model's interval covered ${Math.round(result.interval_coverage_test * 100)}% of its held-out test cases. This interval has not been validated on real farms.`));
      $("yieldResult").append(box);
    } catch (error) { $("yieldErr").textContent = error.message; }
    finally { button.disabled = false; }
  };

  function showProfile(profile, target) {
    target.replaceChildren();
    const box = el("div", "successBox");
    if (profile.profile_photo_url) {
      const header = el("div", "profileHeader");
      const photo = el("img", "profilePhoto"); photo.src = profile.profile_photo_url; photo.alt = `${profile.name}'s profile photo`;
      header.append(photo, el("div", "", `${profile.name}'s farm profile`)); box.append(header);
    }
    box.append(el("p", "quiet", "Your Farmer ID"), el("p", "idBadge", profile.farmer_id),
      el("p", "profileMeta", `${profile.name} / ${profile.village}, ${profile.district}, ${profile.state}`));
    const details = el("dl");
    const addDetail = (label, value) => {
      if (value === null || value === undefined || value === "") return;
      details.append(el("dt", "", label), el("dd", "", String(value)));
    };
    addDetail("Phone", profile.phone);
    addDetail("Email", profile.email);
    addDetail("Postal code", profile.postal_code);
    addDetail("Farm area", `${profile.land_acres} acres`);
    addDetail("Crops", profile.crops.join(", "));
    addDetail("Soil type", profile.soil_type);
    addDetail("Soil N / P / K", [profile.soil_n, profile.soil_p, profile.soil_k].every((value) => value === null) ? "" : [profile.soil_n, profile.soil_p, profile.soil_k].map((value) => value ?? "-").join(" / "));
    addDetail("Soil pH", profile.soil_ph);
    addDetail("Water source", profile.irrigation);
    if (profile.latitude !== null && profile.longitude !== null) addDetail("Farm coordinates", `${profile.latitude}, ${profile.longitude}`);
    addDetail("Farm notes", profile.soil_notes);
    addDetail("Profile created", profile.created_at);
    box.appendChild(details);
    if (profile.files?.length) {
      box.appendChild(el("p", "quiet", "Supporting files"));
      const list = el("ul", "fileList");
      profile.files.forEach((file) => {
        const row = el("li", "quiet");
        const link = el("a", "", file.original_name);
        link.href = `/api/farmers/${encodeURIComponent(profile.farmer_id)}/files/${file.file_id}`;
        link.setAttribute("download", "");
        row.appendChild(link);
        list.appendChild(row);
      });
      box.appendChild(list);
    }
    box.appendChild(el("p", "quiet", "Save this ID to look up the profile again."));
    target.appendChild(box);
  }

  $("profilePhoto").addEventListener("change", (event) => {
    const file = event.currentTarget.files[0]; const preview = $("profilePhotoPreview");
    if (!file) { preview.hidden = true; preview.removeAttribute("src"); return; }
    if (!file.type.startsWith("image/")) { $("farmerErr").textContent = "Choose a JPG, PNG or WEBP photo."; event.currentTarget.value = ""; return; }
    $("farmerErr").textContent = ""; preview.src = URL.createObjectURL(file); preview.hidden = false;
  });

  $("farmerForm").onsubmit = async (event) => {
    event.preventDefault();
    $("farmerErr").textContent = "";
    $("farmerResult").replaceChildren();
    const button = event.currentTarget.querySelector("button[type=submit]");
    button.disabled = true;
    try {
      const profile = await request("/api/farmers", { method: "POST", body: new FormData(event.currentTarget) });
      showProfile(profile, $("farmerResult"));
      $("lookupId").value = profile.farmer_id;
    } catch (error) { $("farmerErr").textContent = error.message; }
    finally { button.disabled = false; }
  };
  $("lookupForm").onsubmit = async (event) => {
    event.preventDefault();
    $("lookupErr").textContent = "";
    $("lookupResult").replaceChildren();
    const farmerId = $("lookupId").value.trim().toUpperCase();
    try { showProfile(await request(`/api/farmers/${encodeURIComponent(farmerId)}`), $("lookupResult")); }
    catch (error) { $("lookupErr").textContent = error.message; }
  };
})();
