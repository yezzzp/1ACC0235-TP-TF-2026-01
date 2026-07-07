const fileInput = document.getElementById('fileInput');
const uploadBox = document.getElementById('uploadBox');
const btnAnalizar = document.getElementById('btnAnalizar');
const loading = document.getElementById('loading');
const resultados = document.getElementById('resultados');

let archivoSeleccionado = null;

uploadBox.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', (e) => {
    archivoSeleccionado = e.target.files[0];
    if (archivoSeleccionado) {
        document.getElementById('uploadText').textContent = `✅ ${archivoSeleccionado.name}`;
        btnAnalizar.disabled = false;
    }
});

btnAnalizar.addEventListener('click', async () => {
    if (!archivoSeleccionado) return;

    loading.classList.remove('hidden');
    resultados.classList.add('hidden');

    const formData = new FormData();
    formData.append('imagen', archivoSeleccionado);

    try {
        const res = await fetch('/predict', { method: 'POST', body: formData });
        const data = await res.json();

        document.getElementById('imgPreview').src = data.imagen_url;

        // Modelo 1
        document.getElementById('m1_q1').textContent = data.modelo1.q1.clase;
        document.getElementById('m1_q2').textContent = data.modelo1.q2.clase;
        document.getElementById('m1_q3').textContent = data.modelo1.q3.clase;
        document.getElementById('m1_tiempo').textContent = data.modelo1.tiempo_ms;

        // Modelo 2
        document.getElementById('m2_q1').textContent = `${data.modelo2.q1.clase} (${data.modelo2.q1.confianza}%)`;
        document.getElementById('m2_q2').textContent = `${data.modelo2.q2.clase} (${data.modelo2.q2.confianza}%)`;
        document.getElementById('m2_q3').textContent = `${data.modelo2.q3.clase} (${data.modelo2.q3.confianza}%)`;
        document.getElementById('m2_tiempo').textContent = data.modelo2.tiempo_ms;

        // Comparación de velocidad
        const ganador = data.modelo1.tiempo_ms < data.modelo2.tiempo_ms ? 'Modelo 1 (Clásico)' : 'Modelo 2 (CNN)';
        const diferencia = Math.abs(data.modelo1.tiempo_ms - data.modelo2.tiempo_ms).toFixed(1);
        document.getElementById('ganadorVelocidad').textContent =
            ` ${ganador} fue más rápido por ${diferencia} ms`;

        loading.classList.add('hidden');
        resultados.classList.remove('hidden');
    } catch (err) {
        alert('Error al procesar la imagen: ' + err);
        loading.classList.add('hidden');
    }
});