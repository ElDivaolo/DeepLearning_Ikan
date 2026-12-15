
// BettaSense: Neural Network 3-8-1. Skor Sigmoid ditafsirkan setelah model menjalani training.
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const rand = (scale) => (Math.random() * 2 - 1) * scale;

  // Dataset sintetis untuk tujuan pembelajaran.
  function makeDataset(count = 520) {
    const data = [];

    for (let i = 0; i < count; i++) {
      const hours = Math.random() * 24;
      const temp = 20 + Math.random() * 14;
      const pellets = Math.random() * 8;

      const score =
        (hours - 10) / 4 -
        (pellets - 3) * 0.28 -
        Math.abs(temp - 27) * 0.055;

      const probability = 1 / (1 + Math.exp(-score));
      const label = probability > 0.5 ? 1 : 0;

      data.push({
        x: normalize([hours, temp, pellets]),
        y: label,
        raw: [hours, temp, pellets]
      });
    }

    return data;
  }

  const normalize = ([h, t, p]) => [
    h / 24,
    (t - 20) / 14,
    p / 8
  ];

  class NeuralNetwork {
    constructor() {
      this.inputSize = 3;
      this.hiddenSize = 8;

      this.W1 = Array.from(
        { length: 3 },
        () => Array.from({ length: 8 }, () => rand(0.7))
      );

      this.b1 = Array.from(
        { length: 8 },
        () => rand(0.2)
      );

      this.W2 = Array.from(
        { length: 8 },
        () => [rand(0.7)]
      );

      this.b2 = [rand(0.2)];

      this.step = 0;
      this.m = this.makeLike(0);
      this.v = this.makeLike(0);
    }

    makeLike(value) {
      return {
        W1: this.W1.map(r => r.map(() => value)),
        b1: this.b1.map(() => value),
        W2: this.W2.map(r => r.map(() => value)),
        b2: this.b2.map(() => value)
      };
    }

    // Forward Propagation
    forward(x) {
      const z1 = this.b1.map((b, j) =>
        b + x.reduce(
          (sum, xi, i) => sum + xi * this.W1[i][j],
          0
        )
      );

      // Aktivasi ReLU
      const a1 = z1.map(v => Math.max(0, v));

      const z2 =
        this.b2[0] +
        a1.reduce(
          (sum, a, j) => sum + a * this.W2[j][0],
          0
        );

      // Aktivasi Sigmoid
      const yhat = 1 / (1 + Math.exp(-clamp(z2, -30, 30)));

      return { z1, a1, z2, yhat };
    }

    predict(x) {
      return this.forward(x).yhat;
    }

    // Backpropagation
    gradients(x, y) {
      const f = this.forward(x);
      const p = clamp(f.yhat, 1e-7, 1 - 1e-7);

      const loss =
        -(y * Math.log(p) + (1 - y) * Math.log(1 - p));

      const dz2 = f.yhat - y;
      const g = this.makeLike(0);

      for (let j = 0; j < 8; j++) {
        g.W2[j][0] = f.a1[j] * dz2;

        const dz1 =
          dz2 *
          this.W2[j][0] *
          (f.z1[j] > 0 ? 1 : 0);

        g.b1[j] = dz1;

        for (let i = 0; i < 3; i++) {
          g.W1[i][j] = x[i] * dz1;
        }
      }

      g.b2[0] = dz2;

      return {
        loss,
        gradients: g,
        prediction: f.yhat
      };
    }

    // Optimizer Adam
    adamUpdate(g, lr, beta1 = 0.9, beta2 = 0.999, epsilon = 1e-8) {
      this.step++;

      const params = ['W1', 'b1', 'W2', 'b2'];

      for (const key of params) {
        const p = this[key];
        const grad = g[key];
        const m = this.m[key];
        const v = this.v[key];

        const rows = p.length;

        for (let i = 0; i < rows; i++) {
          const cols = Array.isArray(p[i]) ? p[i].length : 1;

          for (let j = 0; j < cols; j++) {
            const oldG = Array.isArray(grad[i])
              ? grad[i][j]
              : grad[i];

            if (Array.isArray(p[i])) {
              m[i][j] =
                beta1 * m[i][j] +
                (1 - beta1) * oldG;

              v[i][j] =
                beta2 * v[i][j] +
                (1 - beta2) * oldG * oldG;

              const mh =
                m[i][j] / (1 - Math.pow(beta1, this.step));

              const vh =
                v[i][j] / (1 - Math.pow(beta2, this.step));

              p[i][j] -=
                lr * mh / (Math.sqrt(vh) + epsilon);

            } else {
              m[i] =
                beta1 * m[i] +
                (1 - beta1) * oldG;

              v[i] =
                beta2 * v[i] +
                (1 - beta2) * oldG * oldG;

              const mh =
                m[i] / (1 - Math.pow(beta1, this.step));

              const vh =
                v[i] / (1 - Math.pow(beta2, this.step));

              p[i] -=
                lr * mh / (Math.sqrt(vh) + epsilon);
            }
          }
        }
      }
    }

    // Training
    train(data, epochs, lr, onEpoch) {
      const history = [];

      for (let epoch = 1; epoch <= epochs; epoch++) {

        // Shuffle data
        for (let i = data.length - 1; i > 0; i--) {
          const j = Math.floor(Math.random() * (i + 1));
          [data[i], data[j]] = [data[j], data[i]];
        }

        const batchSize = 26;

        for (
          let start = 0;
          start < data.length;
          start += batchSize
        ) {
          const batch = data.slice(
            start,
            start + batchSize
          );

          const total = this.makeLike(0);

          for (const item of batch) {
            const result = this.gradients(item.x, item.y);

            for (const key of ['W1', 'b1', 'W2', 'b2']) {
              if (Array.isArray(total[key][0])) {
                for (let i = 0; i < total[key].length; i++) {
                  for (let j = 0; j < total[key][i].length; j++) {
                    total[key][i][j] +=
                      result.gradients[key][i][j] / batch.length;
                  }
                }
              } else {
                for (let i = 0; i < total[key].length; i++) {
                  total[key][i] +=
                    result.gradients[key][i] / batch.length;
                }
              }
            }
          }

          this.adamUpdate(total, lr);
        }

        const metrics = this.evaluate(data);

        history.push({
          epoch,
          loss: metrics.loss,
          accuracy: metrics.accuracy
        });

        if (onEpoch) {
          onEpoch(history[history.length - 1]);
        }
      }

      return history;
    }

    // Evaluasi model
    evaluate(data) {
      let loss = 0;
      let correct = 0;

      for (const item of data) {
        const p = clamp(
          this.predict(item.x),
          1e-7,
          1 - 1e-7
        );

        loss += -(
          item.y * Math.log(p) +
          (1 - item.y) * Math.log(1 - p)
        );

        if ((p >= 0.5 ? 1 : 0) === item.y) {
          correct++;
        }
      }

      return {
        loss: loss / data.length,
        accuracy: correct / data.length
      };
    }
  }

  let model = new NeuralNetwork();

  const dataset = makeDataset();

  // Membagi dataset menjadi 80% training dan 20% testing.
  const shuffled = [...dataset];

  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }

  const splitIndex = Math.floor(shuffled.length * 0.8);

  const trainData = shuffled.slice(0, splitIndex);
  const testData = shuffled.slice(splitIndex);

  let isTraining = false;
  let isModelTrained = false;
  let lastHistory = [];

  const canvas = $('networkCanvas');
  const chart = $('trainingChart');

  // Mengatur ukuran canvas
  function fitCanvas(el) {
    if (!el) {
      return { ctx: null, w: 0, h: 0 };
    }

    const rect = el.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;

    el.width = Math.max(1, rect.width * dpr);
    el.height = Math.max(1, rect.height * dpr);

    const ctx = el.getContext('2d');

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    return {
      ctx,
      w: rect.width,
      h: rect.height
    };
  }

  // Visualisasi jaringan saraf
  function drawNetwork() {
    if (!canvas) return;

    const { ctx, w, h } = fitCanvas(canvas);

    if (!ctx || !w || !h) return;

    ctx.clearRect(0, 0, w, h);

    const xs = [w * 0.13, w * 0.5, w * 0.87];

    const inputs = [
      'Waktu makan',
      'Suhu air',
      'Jumlah pakan'
    ];

    const ysIn = [
      h * 0.25,
      h * 0.5,
      h * 0.75
    ];

    const ysHidden = Array.from(
      { length: 8 },
      (_, i) => h * (0.12 + i * 0.108)
    );

    const outY = h / 2;

    ysIn.forEach((y, i) =>
      ysHidden.forEach((hy, j) => {
        const weight = model.W1[i][j];

        ctx.beginPath();
        ctx.moveTo(xs[0] + 13, y);
        ctx.lineTo(xs[1] - 13, hy);

        ctx.strokeStyle = weight >= 0
          ? `rgba(85,217,202,${0.12 + Math.min(0.38, Math.abs(weight) * 0.2)})`
          : `rgba(167,139,250,${0.12 + Math.min(0.38, Math.abs(weight) * 0.2)})`;

        ctx.lineWidth =
          0.7 + Math.min(1.1, Math.abs(weight) * 0.5);

        ctx.stroke();
      })
    );

    ysHidden.forEach((y, j) => {
      ctx.beginPath();
      ctx.moveTo(xs[1] + 13, y);
      ctx.lineTo(xs[2] - 14, outY);

      ctx.strokeStyle =
        `rgba(250,134,168,${0.2 + Math.min(0.4, Math.abs(model.W2[j][0]) * 0.2)})`;

      ctx.lineWidth =
        0.8 + Math.min(1.2, Math.abs(model.W2[j][0]) * 0.5);

      ctx.stroke();
    });

    function node(x, y, color, radius = 10) {
      ctx.beginPath();
      ctx.arc(x, y, radius + 5, 0, Math.PI * 2);
      ctx.fillStyle = color + '16';
      ctx.fill();

      ctx.beginPath();
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fillStyle = '#10243a';
      ctx.fill();

      ctx.lineWidth = 2;
      ctx.strokeStyle = color;
      ctx.stroke();
    }

    ysIn.forEach((y, i) => {
      node(xs[0], y, '#55d9ca', 9);

      ctx.fillStyle = '#b9cadb';
      ctx.font = '9px DM Sans';
      ctx.textAlign = 'right';

      ctx.fillText(inputs[i], xs[0] - 19, y + 3);
    });

    ysHidden.forEach(y => {
      node(xs[1], y, '#a78bfa', 7);
    });

    node(xs[2], outY, '#fa86a8', 12);

    ctx.fillStyle = '#d7e5f1';
    ctx.font = '10px DM Sans';
    ctx.textAlign = 'center';
    ctx.fillText('Prediksi', xs[2], outY + 34);

    ctx.fillStyle = '#8198af';
    ctx.font = '8px DM Sans';

    ctx.fillText('INPUT', xs[0], h - 5);
    ctx.fillText('HIDDEN', xs[1], h - 5);
    ctx.fillText('OUTPUT', xs[2], h - 5);
  }

  // Grafik training
  function drawChart(history = []) {
    const { ctx, w, h } = fitCanvas(chart);

    if (!ctx || !w || !h) return;

    ctx.clearRect(0, 0, w, h);

    const pad = {
      l: 35,
      r: 12,
      t: 14,
      b: 25
    };

    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;

    ctx.font = '9px DM Sans';
    ctx.textAlign = 'right';
    ctx.fillStyle = '#8298ad';

    for (let i = 0; i <= 4; i++) {
      const y = pad.t + ph * i / 4;

      ctx.strokeStyle = 'rgba(177,204,231,.10)';
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(w - pad.r, y);
      ctx.stroke();

      ctx.fillText(
        (1 - i / 4).toFixed(2),
        pad.l - 8,
        y + 3
      );
    }

    ctx.textAlign = 'center';

    ctx.fillText(
      'Epoch',
      pad.l + pw / 2,
      h - 4
    );

    if (!history.length) {
      ctx.textAlign = 'center';
      ctx.fillStyle = '#71869c';
      ctx.font = '11px DM Sans';

      ctx.fillText(
        'Grafik akan muncul setelah training dijalankan',
        w / 2,
        h / 2
      );

      return;
    }

    const maxLoss = Math.max(
      1,
      ...history.map(x => x.loss)
    );

    function line(key, color, transform) {
      ctx.beginPath();

      history.forEach((d, i) => {
        const x =
          pad.l +
          (history.length === 1
            ? 0
            : i / (history.length - 1)) * pw;

        const value = transform(d[key]);

        const y =
          pad.t +
          (1 - clamp(value, 0, 1)) * ph;

        if (i === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      });

      ctx.strokeStyle = color;
      ctx.lineWidth = 2.2;
      ctx.lineJoin = 'round';
      ctx.stroke();
    }

    line('loss', '#fa86a8', v => v / maxLoss);
    line('accuracy', '#55d9ca', v => v);
  }

  // Prediksi kondisi ikan
  function setPrediction() {
    const h = Number($('hours').value);
    const t = Number($('temperature').value);
    const pellets = Number($('pellets').value);

    $('hoursValue').textContent = h;
    $('temperatureValue').textContent = t;
    $('pelletsValue').textContent = pellets;

    const score = clamp(
      model.predict(normalize([h, t, pellets])),
      0,
      1
    );

    const pct = Math.round(score * 100);

    $('probability').textContent = pct + '%';

    $('resultOrb').style.background =
      `conic-gradient(${score >= 0.5 ? '#55d9ca' : '#a78bfa'} ${pct * 3.6}deg,#29435a 0deg)`;

    $('confidenceBar').style.width = pct + '%';

    $('scoreLabel').textContent = isModelTrained
      ? `${pct}% · ${score >= 0.5 ? 'Kelas 1' : 'Kelas 0'}`
      : `${pct}% · output awal`;

    if (!isModelTrained) {
      $('resultKicker').textContent = 'MODEL BELUM DILATIH';
      $('resultTitle').textContent = 'Latih model terlebih dahulu';

      $('resultDescription').textContent =
        'Angka yang terlihat hanya output awal dari bobot acak. Klik “Mulai training” agar model mempelajari pola dataset simulasi sebelum skor ini ditafsirkan.';

      return;
    }

    if (score >= 0.5) {
      $('resultKicker').textContent = 'OUTPUT / KELAS 1';
      $('resultTitle').textContent = 'Cenderung perlu pakan';

      $('resultDescription').textContent =
        `Skor Sigmoid model adalah ${pct}%. Karena melewati ambang 50%, model memilih kelas 1 (perlu pakan) berdasarkan pola dataset sintetis.`;

    } else {
      $('resultKicker').textContent = 'OUTPUT / KELAS 0';
      $('resultTitle').textContent = 'Cenderung belum perlu';

      $('resultDescription').textContent =
        `Skor Sigmoid model adalah ${pct}%. Karena di bawah 50%, model memilih kelas 0 (belum perlu pakan) berdasarkan pola dataset sintetis.`;
    }
  }

  // Menambahkan log training
  function addLog(message) {
    const box = $('trainingLog');
    const empty = box.querySelector('.log-empty');

    if (empty) empty.remove();

    const line = document.createElement('div');

    line.className = 'log-line';
    line.innerHTML = message;

    box.prepend(line);

    $('logCount').textContent =
      box.children.length + ' RECORDS';
  }

  // Memperbarui metrik
  function updateMetrics(item) {
    $('finalLoss').textContent =
      item.loss.toFixed(4);

    $('finalAccuracy').textContent =
      (item.accuracy * 100).toFixed(1) + '%';

    $('finalEpoch').textContent = item.epoch;
  }

  // Menjalankan training model
  async function trainModel() {
    if (isTraining) return;

    isTraining = true;

    const trainButton = $('trainBtn');

    trainButton.disabled = true;
    trainButton.textContent = 'Training berjalan…';

    $('trainingStatus').textContent =
      'Forward → Loss → Backpropagation → Adam';

    $('trainingLog').innerHTML = '';

    const epochs = Number($('epochs').value);
    const lr = Number($('learningRate').value);

    lastHistory = [];

    addLog(
      `<b>START</b> · ${dataset.length} data · ${epochs} epoch · learning rate ${lr.toFixed(3)}`
    );

    try {
      for (let e = 1; e <= epochs; e++) {
        const item = model.train(trainData, 1, lr)[0];

        const testMetrics = model.evaluate(testData);

        item.testAccuracy = testMetrics.accuracy;
        item.epoch = e;

        lastHistory.push(item);

        if (
          e === 1 ||
          e % Math.max(1, Math.floor(epochs / 10)) === 0 ||
          e === epochs
        ) {
          drawChart(lastHistory);
          updateMetrics(item);
          drawNetwork();

          $('trainingStatus').textContent =
            `Training ${e} / ${epochs} epoch`;

          addLog(
            `<b>EPOCH ${String(e).padStart(3, '0')}</b> · loss ${item.loss.toFixed(4)} · train ${(item.accuracy * 100).toFixed(1)}% · test ${(item.testAccuracy * 100).toFixed(1)}%`
          );

          await new Promise(resolve =>
            setTimeout(resolve, 12)
          );
        }
      }

      isModelTrained = true;

      const finalTest = model.evaluate(testData);

      $('trainingStatus').textContent =
        'Training selesai · model siap diuji';

      trainButton.textContent =
        '▶ Training selesai — latih lagi';

      setPrediction();

      addLog(
        `<b>DONE</b> · Akurasi data testing ${(finalTest.accuracy * 100).toFixed(1)}%. Skor uji kondisi kini menggunakan model yang sudah dilatih.`
      );

    } catch (error) {
      console.error('Training error:', error);

      $('trainingStatus').textContent =
        'Training gagal. Periksa Console browser.';

      addLog(
        `<b>ERROR</b> · ${String(error.message || error)}`
      );

      trainButton.textContent = 'Coba training lagi';

    } finally {
      isTraining = false;
      trainButton.disabled = false;
    }
  }

  // Reset model
  function resetModel() {
    if (isTraining) return;

    model = new NeuralNetwork();
    isModelTrained = false;
    lastHistory = [];

    $('trainingLog').innerHTML =
      '<div class="log-empty">Model di-reset. Jalankan training untuk memulai eksperimen baru.</div>';

    $('logCount').textContent = '0 RECORDS';

    $('finalLoss').textContent = '—';
    $('finalAccuracy').textContent = '—';
    $('finalEpoch').textContent = '0';

    $('trainingStatus').textContent = 'Model siap dilatih';

    $('trainBtn').disabled = false;
    $('trainBtn').textContent = '▶ Mulai training';

    drawNetwork();
    drawChart([]);
    setPrediction();
  }

  // Memeriksa elemen HTML
  const requiredIds = [
    'hours',
    'temperature',
    'pellets',
    'hoursValue',
    'temperatureValue',
    'pelletsValue',
    'predictBtn',
    'trainBtn',
    'resetBtn',
    'epochs',
    'learningRate',
    'networkCanvas',
    'trainingChart',
    'probability',
    'resultOrb',
    'confidenceBar',
    'scoreLabel',
    'resultKicker',
    'resultTitle',
    'resultDescription',
    'trainingLog',
    'logCount',
    'trainingStatus',
    'finalLoss',
    'finalAccuracy',
    'finalEpoch'
  ];

  const missingIds = requiredIds.filter(id => !$(id));

  if (missingIds.length) {
    console.error(
      'BettaSense: elemen HTML tidak ditemukan:',
      missingIds.join(', ')
    );

    return;
  }

  // Event input
  ['hours', 'temperature', 'pellets'].forEach(id => {
    $(id).addEventListener('input', () => {
      const valueId = id + 'Value';
      $(valueId).textContent = $(id).value;
    });
  });

  $('predictBtn').addEventListener(
    'click',
    setPrediction
  );

  $('trainBtn').addEventListener(
    'click',
    trainModel
  );

  $('resetBtn').addEventListener(
    'click',
    resetModel
  );

  $('epochs').addEventListener('input', () => {
    $('epochsValue').textContent = $('epochs').value;
  });

  $('learningRate').addEventListener('input', () => {
    $('lrValue').textContent =
      Number($('learningRate').value).toFixed(3);
  });

  window.addEventListener('resize', () => {
    drawNetwork();
    drawChart(lastHistory);
  });

  // Inisialisasi tampilan
  drawNetwork();
  drawChart([]);
  setPrediction();

})();
