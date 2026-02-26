document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('csv-upload');
    const fileInfo = document.getElementById('file-info');
    const filenameDisplay = document.getElementById('filename-display');
    const uploadBtn = document.getElementById('upload-btn');
    const loader = document.getElementById('loader');

    // Section Visibility Helpers
    const show = (el) => el.classList.remove('hidden');
    const hide = (el) => el.classList.add('hidden');

    // 1. Upload Logic
    dropZone.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            filenameDisplay.textContent = e.target.files[0].name;
            show(fileInfo);
        }
    });

    uploadBtn.addEventListener('click', async () => {
        const file = fileInput.files[0];
        if (!file) return;

        show(loader);
        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (response.ok) {
                renderEDA(data.eda);
                populateTargetCols(data.eda.basic_stats.columns);
                show(document.getElementById('eda-section'));
                show(document.getElementById('train-section'));
                hide(document.getElementById('upload-section'));
            } else {
                alert("Upload failed: " + data.detail);
            }
        } catch (error) {
            console.error(error);
            alert("Error connecting to server");
        } finally {
            hide(loader);
        }
    });

    // 2. EDA Rendering
    function renderEDA(eda) {
        document.getElementById('shape-val').textContent = `${eda.basic_stats.shape[0]} × ${eda.basic_stats.shape[1]}`;
        document.getElementById('columns-val').textContent = eda.basic_stats.columns.length;

        // Missing Values Table
        const mTable = createTable(['Column', 'Missing Count', 'Type'],
            Object.keys(eda.basic_stats.missing_values).map(col => [
                col,
                eda.basic_stats.missing_values[col],
                eda.basic_stats.dtypes[col]
            ])
        );
        document.getElementById('missing-table-container').innerHTML = '';
        document.getElementById('missing-table-container').appendChild(mTable);

        // Heatmap
        if (eda.correlation_matrix) {
            document.getElementById('corr-heatmap').src = `data:image/png;base64,${eda.correlation_matrix}`;
        } else {
            document.getElementById('heatmap').innerHTML = '<p style="padding: 2rem;">No numerical data for correlation heatmap.</p>';
        }

        // Summary Stats (simplified selection)
        const summaryKeys = Object.keys(eda.summary_stats);
        if (summaryKeys.length > 0) {
            const rowKeys = Object.keys(eda.summary_stats[summaryKeys[0]]); // count, mean, std, etc.
            const sTable = createTable(['Stat', ...summaryKeys], rowKeys.map(rk => [
                rk, ...summaryKeys.map(sk => eda.summary_stats[sk][rk].toFixed(2))
            ]));
            document.getElementById('summary-table-container').innerHTML = '';
            document.getElementById('summary-table-container').appendChild(sTable);
        }
    }

    function createTable(headers, rows) {
        const table = document.createElement('table');
        const thead = `<thead><tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr></thead>`;
        const tbody = `<tbody>${rows.map(r => `<tr>${r.map(v => `<td>${v}</td>`).join('')}</tr>`).join('')}</tbody>`;
        table.innerHTML = thead + tbody;
        return table;
    }

    // 3. Training Config Logic
    const probTypeSelect = document.getElementById('problem-type-select');
    const modelSelect = document.getElementById('model-select');

    const modelOptions = {
        'Classification': ['Logistic Regression', 'Decision Tree', 'Random Forest'],
        'Regression': ['Linear Regression', 'Decision Tree Regressor', 'Random Forest Regressor'],
        'Clustering': ['KMeans']
    };

    function updateModelOptions() {
        const type = probTypeSelect.value;
        modelSelect.innerHTML = modelOptions[type].map(m => `<option value="${m}">${m}</option>`).join('');
    }

    probTypeSelect.addEventListener('change', updateModelOptions);
    updateModelOptions();

    function populateTargetCols(cols) {
        const select = document.getElementById('target-col-select');
        select.innerHTML = cols.map(c => `<option value="${c}">${c}</option>`).join('');
    }

    // 4. Model Training Event
    document.getElementById('train-btn').addEventListener('click', async () => {
        const target = document.getElementById('target-col-select').value;
        const probType = probTypeSelect.value;
        const model = modelSelect.value;

        show(loader);
        const formData = new FormData();
        formData.append('target_column', target);
        formData.append('problem_type', probType);
        formData.append('selected_model', model);

        try {
            const response = await fetch('/train', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (response.ok) {
                renderResults(data);
            } else {
                alert("Training failed: " + data.detail);
            }
        } catch (error) {
            alert("Error training model");
        } finally {
            hide(loader);
        }
    });

    function renderResults(data) {
        const resultsArea = document.getElementById('results-area');
        const metricsOutput = document.getElementById('metrics-output');
        show(resultsArea);

        metricsOutput.innerHTML = Object.keys(data.metrics).map(m => `
            <div class="metric-card">
                <label style="font-size: 0.8rem; opacity: 0.6; display:block;">${m.toUpperCase()}</label>
                <div style="font-size: 1.5rem; font-weight: 600;">${data.metrics[m]}</div>
            </div>
        `).join('');

        const featImpSection = document.getElementById('feature-importance-container');
        if (data.feature_importance) {
            show(featImpSection);
            document.getElementById('feat-imp-img').src = `data:image/png;base64,${data.feature_importance}`;
        } else {
            hide(featImpSection);
        }

        resultsArea.scrollIntoView({ behavior: 'smooth' });
    }

    // Tab Logic
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.add('hidden'));

            btn.classList.add('active');
            show(document.getElementById(btn.dataset.tab));
        });
    });
});
