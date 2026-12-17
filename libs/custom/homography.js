// Interactive homography tool for the NFL field mapping post
// (markup in _includes/homography.html, styles in homography.css)

// Constants
// Canvases are drawn at the screen's pixel density (capped at 2x) so they stay sharp
const dpr = Math.min(window.devicePixelRatio || 1, 2);
const lineWidth = 2 * dpr;
const numHeight = 2; // 6 feet
const numWidth = 4 / 3; // 4 feet
const numDistanceYardLine = 2/3; // 2 feet
const hashMarkLength = 2;
const hashMarkMidHeight = 6 + 6/36; // 18 feet 6 inches from the center
const minPoints = 4;

// Field size in yards
const pitchWidth = 120;
const pitchHeight = 53 + 1/3;

// Elements
const tool = document.getElementById('homographyTool');
const imageLoader = document.getElementById('imageLoader');
const imageCanvas = document.getElementById('imageCanvas');
const pointsImageCanvas = document.getElementById('pointsImageCanvas');
const templateCanvas = document.getElementById('templateCanvas');
const pointsTemplateCanvas = document.getElementById('pointsTemplateCanvas');
const templateContainer = document.getElementById('templateContainer');
const canvasContainer = document.getElementById('canvasContainer');
const removeLastPointButton = document.getElementById('removeLastPoint');
const resetButton = document.getElementById('resetPoints');
const computeHomographyButton = document.getElementById('computeHomography');
const sampleButton = document.getElementById('loadSample');
const statusLine = document.getElementById('hgStatus');
const templateCount = document.getElementById('templateCount');
const imageCount = document.getElementById('imageCount');

// Contexts
const ctxPointsImage = pointsImageCanvas.getContext('2d');
const ctxTemplate = templateCanvas.getContext('2d');
const ctxPointsTemplate = pointsTemplateCanvas.getContext('2d');

// Variables
let scaleFactorWidth, scaleFactorHeight;
let img = new Image();
let pointsImage = [];
let pointsTemplate = [];
let lines = [];
let templateImage, sourceImage;
let drag = null; // { canvas, points, index } while a point is being moved
let isWarped = false;

// Marker colours: the same index has the same colour on both views, so
// matching pairs are easy to spot
const colors = ['#5b63fe', '#f43f5e', '#10b981', '#f59e0b', '#06b6d4',
                '#a855f7', '#ec4899', '#84cc16', '#f97316', '#64748b'];


// OpenCV.js is ~3 MB, so it is only downloaded when the tool is about to be
// used: when it scrolls near the viewport, or as soon as the user interacts.
const OPENCV_URL = 'https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.10.0-release.1/dist/opencv.js';
let openCVReady = null;

function loadOpenCV() {
    if (openCVReady) return openCVReady;

    openCVReady = new Promise((resolve, reject) => {
        const script = document.createElement('script');
        script.src = OPENCV_URL;
        script.async = true;
        script.onload = () => {
            // Depending on the build, `cv` is a promise, a ready module, or a module still initializing
            if (typeof cv.then === 'function') {
                cv.then(module => { window.cv = module; resolve(); });
            } else if (cv.Mat) {
                resolve();
            } else {
                cv.onRuntimeInitialized = resolve;
            }
        };
        script.onerror = () => reject(new Error('Failed to load OpenCV.js from ' + OPENCV_URL));
        document.head.appendChild(script);
    }).then(buildTemplateMat).catch(error => {
        openCVReady = null; // allow a retry on the next interaction
        throw error;
    });

    return openCVReady;
}

// Copy the template canvas into an OpenCV matrix (the image that gets warped)
function buildTemplateMat() {
    if (templateImage) templateImage.delete();
    let imgData = ctxTemplate.getImageData(0, 0, templateCanvas.width, templateCanvas.height);
    templateImage = new cv.Mat(templateCanvas.height, templateCanvas.width, cv.CV_8UC4);
    templateImage.data.set(new Uint8Array(imgData.data.buffer));
}

// Size the template canvases and draw the field, with one scale for both
// axes so it keeps the real proportions
function setupTemplate() {
    const scale = (templateContainer.clientWidth * dpr - 2 * lineWidth) / pitchWidth;
    scaleFactorWidth = scaleFactorHeight = scale;
    templateCanvas.width = pointsTemplateCanvas.width = Math.round(pitchWidth * scale + 2 * lineWidth);
    templateCanvas.height = pointsTemplateCanvas.height = Math.round(pitchHeight * scale + 2 * lineWidth);
    templateContainer.style.aspectRatio = templateCanvas.width + ' / ' + templateCanvas.height;

    lines = [];
    ctxTemplate.setTransform(1, 0, 0, 1, 0, 0);
    ctxTemplate.fillStyle = 'black';
    ctxTemplate.fillRect(0, 0, templateCanvas.width, templateCanvas.height);
    ctxTemplate.strokeStyle = 'red';
    ctxTemplate.lineWidth = lineWidth;
    // Translate to avoid cropping the outer lines
    ctxTemplate.translate(lineWidth, lineWidth);
    drawNflTemplate(ctxTemplate);
}


// The template is plain canvas drawing, so show it right away
setupTemplate();

if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(entries => {
        if (entries.some(entry => entry.isIntersecting)) {
            observer.disconnect();
            loadOpenCV().catch(console.error);
        }
    }, { rootMargin: '600px 0px' });
    observer.observe(tool);
} else {
    loadOpenCV().catch(console.error);
}

// ---- Event listeners ----

imageLoader.addEventListener('change', () => {
    if (imageLoader.files[0]) loadFile(imageLoader.files[0]);
});
sampleButton.addEventListener('click', loadSample);
removeLastPointButton.addEventListener('click', removeLastPoint);
resetButton.addEventListener('click', resetPoints);
computeHomographyButton.addEventListener('click', () => {
    computeHomography().catch(error => {
        console.error(error);
        setStatus('Something went wrong computing the homography. Try moving the points and compute again.', 'error');
    });
});

[
    [pointsTemplateCanvas, pointsTemplate, ctxPointsTemplate],
    [pointsImageCanvas, pointsImage, ctxPointsImage]
].forEach(([canvas, points, ctx]) => {
    canvas.addEventListener('mousedown', event => handleClick(event, canvas, points, ctx));
    canvas.addEventListener('mousemove', event => dragPoint(event, canvas, points, ctx));
});
window.addEventListener('mouseup', releasePoint);

// Touch: a tap adds a point (through the emulated mousedown), and a drag that
// starts on an existing point moves it instead of scrolling the page
[
    [pointsTemplateCanvas, pointsTemplate, ctxPointsTemplate],
    [pointsImageCanvas, pointsImage, ctxPointsImage]
].forEach(([canvas, points, ctx]) => {
    canvas.addEventListener('touchstart', event => {
        if (event.touches.length !== 1) return;
        const index = clickedPoint(canvasPoint(event.touches[0], canvas), points, canvas);
        if (index == null) return;
        event.preventDefault();
        drag = { canvas, points, index };
    }, { passive: false });
    canvas.addEventListener('touchmove', event => {
        if (!drag || drag.canvas !== canvas) return;
        event.preventDefault();
        dragPoint(event.touches[0], canvas, points, ctx);
    }, { passive: false });
    canvas.addEventListener('touchend', event => {
        if (!drag) return;
        event.preventDefault();
        releasePoint();
    });
});

// Drag and drop an image file onto the image panel
['dragenter', 'dragover'].forEach(type => canvasContainer.addEventListener(type, event => {
    event.preventDefault();
    canvasContainer.classList.add('is-dragover');
}));
['dragleave', 'drop'].forEach(type => canvasContainer.addEventListener(type, () => {
    canvasContainer.classList.remove('is-dragover');
}));
canvasContainer.addEventListener('drop', event => {
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) loadFile(file);
});

updateUI();

// ---- Image loading ----

function loadFile(file) {
    const reader = new FileReader();
    reader.onload = event => showImage(event.target.result);
    reader.readAsDataURL(file);
}

function loadSample() {
    sampleButton.disabled = true;
    showImage(tool.dataset.sample);
}

function showImage(src) {
    setStatus('Loading image…');
    img.onload = async function() {
        try {
            await loadOpenCV();
        } catch (error) {
            console.error(error);
            sampleButton.disabled = false;
            setStatus('Could not load OpenCV.js. Check your connection and try again.', 'error');
            return;
        }
        if (sourceImage) sourceImage.delete();
        sourceImage = cv.imread(img);

        // Fit the image to the panel width, keeping its aspect ratio
        const containerWidth = canvasContainer.parentElement.clientWidth;
        let newWidth = img.width;
        let newHeight = img.height;
        if (newWidth > containerWidth) {
            newWidth = containerWidth;
            newHeight = Math.round(newWidth * img.height / img.width);
        }

        canvasContainer.style.width = newWidth + 'px';
        canvasContainer.style.height = newHeight + 'px';
        newWidth = Math.round(newWidth * dpr);
        newHeight = Math.round(newHeight * dpr);

        // Points are clicked in display pixels, so the image the template is
        // warped onto must have the canvas size, not the photo's full size
        if (newWidth !== sourceImage.cols || newHeight !== sourceImage.rows) {
            let resized = new cv.Mat();
            cv.resize(sourceImage, resized, new cv.Size(newWidth, newHeight), 0, 0, cv.INTER_AREA);
            sourceImage.delete();
            sourceImage = resized;
        }

        canvasContainer.classList.add('is-loaded');
        imageCanvas.width = pointsImageCanvas.width = newWidth;
        imageCanvas.height = pointsImageCanvas.height = newHeight;

        // A new image means new correspondences
        pointsImage.length = 0;
        pointsTemplate.length = 0;
        isWarped = false;
        redrawPoints();
        cv.imshow('imageCanvas', sourceImage);
        sampleButton.disabled = false;
        updateUI();
    };
    img.onerror = () => {
        sampleButton.disabled = false;
        setStatus('That file could not be read as an image.', 'error');
    };
    img.src = src;
}

// ---- Points ----

// Mouse position in canvas pixels (the canvas may be drawn at a different CSS size)
function canvasPoint(event, canvas) {
    const rect = canvas.getBoundingClientRect();
    return {
        x: (event.clientX - rect.left) * canvas.width / rect.width,
        y: (event.clientY - rect.top) * canvas.height / rect.height
    };
}

function handleClick(event, canvas, pointsArray, ctx) {
    if (event.button !== 0) return;
    const point = canvasPoint(event, canvas);
    const index = clickedPoint(point, pointsArray, canvas);

    // Grab an existing point to move it...
    if (index != null) {
        drag = { canvas, points: pointsArray, index };
        canvas.classList.add('is-dragging');
        return;
    }

    // ...or add a new one
    pointsArray.push(point);
    drawPointWithIndex(ctx, point, pointsArray.length - 1);
    updateUI();
}

function clickedPoint(point, pointsArray, canvas) {
    for (let i = pointsArray.length - 1; i >= 0; i--) {
        const p = pointsArray[i];
        if (Math.hypot(p.x - point.x, p.y - point.y) <= markerScale(canvas) * 14) return i;
    }
    return null;
}

function dragPoint(event, canvas, pointsArray, ctx) {
    const point = canvasPoint(event, canvas);

    if (!drag || drag.canvas !== canvas) {
        canvas.classList.toggle('is-grab', clickedPoint(point, pointsArray, canvas) != null);
        return;
    }

    pointsArray[drag.index] = point;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    pointsArray.forEach((p, i) => drawPointWithIndex(ctx, p, i));
}

function releasePoint() {
    if (!drag) return;
    drag.canvas.classList.remove('is-dragging');
    drag = null;
    updateUI();
}

// Canvas pixels per CSS pixel for markers; smaller markers on small canvases (phones)
function markerScale(canvas) {
    const cssWidth = canvas.clientWidth || canvas.width;
    return (canvas.width / cssWidth) * (cssWidth < 480 ? 0.8 : 1);
}

function drawPointWithIndex(ctx, point, index) {
    const color = colors[index % colors.length];
    const k = markerScale(ctx.canvas);

    ctx.save();
    // soft shadow so markers read on any background
    ctx.shadowColor = 'rgba(0, 0, 0, .35)';
    ctx.shadowBlur = 4 * k;
    ctx.shadowOffsetY = k;
    ctx.beginPath();
    ctx.arc(point.x, point.y, 10 * k, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.shadowColor = 'transparent';
    ctx.lineWidth = 2 * k;
    ctx.strokeStyle = '#fff';
    ctx.stroke();

    ctx.fillStyle = '#fff';
    ctx.font = `600 ${11 * k}px Graphik, Arial, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(index + 1, point.x, point.y + 0.5 * k);
    ctx.restore();
}

function removeLastPoint() {
    if (pointsImage.length > pointsTemplate.length) {
        pointsImage.pop();
    } else if (pointsImage.length < pointsTemplate.length) {
        pointsTemplate.pop();
    } else {
        pointsImage.pop();
        pointsTemplate.pop();
    }
    redrawPoints();
    updateUI();
}

function resetPoints() {
    pointsImage.length = 0;
    pointsTemplate.length = 0;
    redrawPoints();
    if (sourceImage && isWarped) cv.imshow('imageCanvas', sourceImage);
    isWarped = false;
    updateUI();
}

function redrawPoints() {
    ctxPointsImage.clearRect(0, 0, pointsImageCanvas.width, pointsImageCanvas.height);
    pointsImage.forEach((point, index) => drawPointWithIndex(ctxPointsImage, point, index));

    ctxPointsTemplate.clearRect(0, 0, pointsTemplateCanvas.width, pointsTemplateCanvas.height);
    pointsTemplate.forEach((point, index) => drawPointWithIndex(ctxPointsTemplate, point, index));
}

// ---- UI state ----

function plural(n) {
    return n + (n === 1 ? ' point' : ' points');
}

function setStatus(text, state) {
    statusLine.textContent = text;
    statusLine.className = 'hg-status' + (state ? ' is-' + state : '');
}

function updateUI() {
    const hasImage = canvasContainer.classList.contains('is-loaded');
    const nT = pointsTemplate.length;
    const nI = pointsImage.length;
    const ready = hasImage && nT === nI && nT >= minPoints;

    templateCount.textContent = plural(nT);
    imageCount.textContent = hasImage ? plural(nI) : 'no image yet';
    templateCount.classList.toggle('is-ready', ready);
    imageCount.classList.toggle('is-ready', ready);

    computeHomographyButton.disabled = !ready;
    removeLastPointButton.disabled = nT + nI === 0;
    resetButton.disabled = nT + nI === 0 && !isWarped;

    if (!hasImage) {
        setStatus('Upload an image, then click the same spots on the template and on your image.');
    } else if (ready) {
        setStatus(isWarped
            ? 'Template warped onto your image. Drag any point to refine it and compute again.'
            : `${nT} matching pairs, ready to compute.`, isWarped ? 'done' : 'ready');
    } else if (nT !== nI) {
        const [more, where] = nT > nI ? [nT - nI, 'your image'] : [nI - nT, 'the template'];
        setStatus(`Add ${plural(more)} on ${where} to match the other view.`);
    } else {
        const left = minPoints - nT;
        setStatus(nT === 0
            ? 'Click a spot on the template, then the same spot on your image. You need at least 4 pairs.'
            : `${plural(nT).replace('point', 'pair')} so far, ${left} more to go.`);
    }
}

function drawLine(ctx, point1, point2) {
    ctx.beginPath();
    ctx.moveTo(point1.x, point1.y);
    ctx.lineTo(point2.x, point2.y);
    ctx.stroke();
}

function addLine(point1, point2) {
    lines.push({ start: point1, end: point2 });
}

function scalePoint(point, scaleFactorWidth, scaleFactorHeight) {
    return { x: point.x * scaleFactorWidth, y: point.y * scaleFactorHeight };
}

function drawAllLines(ctx, scaleFactorWidth, scaleFactorHeight) {
    lines.forEach(line => {
        var scaledStart = scalePoint(line.start, scaleFactorWidth, scaleFactorHeight);
        var scaledEnd = scalePoint(line.end, scaleFactorWidth, scaleFactorHeight);
        drawLine(ctx, scaledStart, scaledEnd)
    });
}


async function computeHomography() {
    if (pointsImage.length !== pointsTemplate.length || pointsImage.length < minPoints) return;

    computeHomographyButton.classList.add('is-busy');
    await loadOpenCV();

    // Convert points to cv.Mat format
    let imagePoints = cv.matFromArray(pointsImage.length, 1, cv.CV_32FC2, pointsImage.flatMap(point => [point.x, point.y]));
    let templatePoints = cv.matFromArray(pointsTemplate.length, 1, cv.CV_32FC2, pointsTemplate.flatMap(point => [point.x, point.y]));

    // Compute homography
    let homography = cv.findHomography(templatePoints, imagePoints);
    imagePoints.delete();
    templatePoints.delete();
    computeHomographyButton.classList.remove('is-busy');

    // An empty result means the points are degenerate (e.g. colinear)
    if (homography.empty()) {
        homography.delete();
        setStatus('No homography fits these points. Make sure they are not all on one line.', 'error');
        return;
    }

    // Warp the template image using the homography
    let warpedTemplate = new cv.Mat();
    cv.warpPerspective(templateImage, warpedTemplate, homography, sourceImage.size());

    // Paint the warped pitch lines onto the source image in a solid colour
    // (a blend disappears on green grass and white lines)
    let mask = new cv.Mat();
    cv.cvtColor(warpedTemplate, mask, cv.COLOR_RGBA2GRAY);
    cv.threshold(mask, mask, 30, 255, cv.THRESH_BINARY);
    let result = sourceImage.clone();
    result.setTo(new cv.Scalar(255, 214, 10, 255), mask);
    cv.imshow('imageCanvas', result);

    warpedTemplate.delete();
    mask.delete();
    result.delete();

    isWarped = true;
    updateUI();
    return homography;
}

function drawTextInBox(ctx, text, x, y, boxWidth, boxHeight, mirror = true) {
    let fontSize = 10; // Start with a standard font size and adjust as needed
    ctx.font = `${fontSize}px sans-serif`;

    // Increase or decrease font size to fit the box
    while (ctx.measureText(text).width < boxWidth && ctx.measureText('M').width < boxHeight) {
        fontSize++;
        ctx.font = `${fontSize}px sans-serif`;
    }

    // Once the text exceeds the box width or height, reduce the font size
    while (ctx.measureText(text).width > boxWidth || ctx.measureText('M').width > boxHeight) {
        fontSize--;
        ctx.font = `${fontSize}px sans-serif`;
    }

    // If mirror is true, flip the context horizontally 
    if (mirror) {
        ctx.save(); // Save the current state
        ctx.scale(-1, -1); // Flip the context
        x = -x - boxWidth; // Adjust the x coordinate for the flipped context
        y = -y - boxHeight;
    }

    // Draw the text in the box
    ctx.fillText(text, x, y + fontSize); // y + fontSize because y is the baseline of the text

    // If mirror is true, restore the context to its original state
    if (mirror) {
        ctx.restore();
    }
}

function drawPitchNumbers(ctx) {
    ctx.fillStyle = "red";
    const textBoxWidth = numWidth * scaleFactorWidth
    const textBoxHeight = numHeight * scaleFactorHeight
    const numbers = ["10", "20", "30", "40", "50", "40", "30", "20", "10"];
    
    for (let mirror = 0; mirror < 2; mirror++) {
        let counter = 1;

        if (mirror == 0) {
            yPos = (pitchHeight / 4  * scaleFactorHeight) - (numHeight * scaleFactorHeight)
        } else {
            yPos = (pitchHeight * (3/ 4)  * scaleFactorHeight) - (numHeight * scaleFactorHeight)
        }

        for (let number of numbers) {
            yardLine = (10 * scaleFactorWidth) + 10 * counter * scaleFactorWidth;

            if (mirror == 0) {
                number = number.split("").reverse().join("");
            }

            // iterate again over string
            for (let i = 0; i < number.length; i++) {
                // Number at the left of the yard line
                if (i == 0) {
                    xPos = yardLine - (textBoxWidth + (numDistanceYardLine * scaleFactorWidth));
                } else {
                    xPos = yardLine + (numDistanceYardLine * scaleFactorWidth)
                }
                drawTextInBox(ctx, number[i], xPos, yPos, textBoxWidth, textBoxHeight, mirror != 1 );
            }

            counter += 1;
        }
    }
}

function drawNflTemplate(ctx) {
    // Side lines
    addLine({ x: 0, y: 0 }, { x: 0, y: pitchHeight });
    addLine({ x: pitchWidth, y: 0 }, { x: pitchWidth, y: pitchHeight });

    // End lines
    addLine({ x: 0, y: 0 }, { x: pitchWidth, y: 0 });
    addLine({ x: 0, y: pitchHeight }, { x: pitchWidth, y: pitchHeight });

    // Yard lines
    for (let i = 10; i < pitchWidth - 5; i += 5) {
        addLine({ x: i, y: 0 }, { x: i, y: pitchHeight });
    }

    // Hash marks
    const pitchCenterY = pitchHeight / 2;
    for (let i = 10; i < pitchWidth - 10; i += 1) {
        // Avoid the yard lines
        if (i % 5 != 0) {   
            // Top          
            addLine({ x: i, y: 0 }, { x: i, y: hashMarkLength });
            // Top middle
            addLine({ x: i, y: pitchCenterY - hashMarkMidHeight / 2 - hashMarkLength / 2 }, { x: i,  y: pitchCenterY - hashMarkMidHeight / 2 +  hashMarkLength / 2});
            // Bottom middle
            addLine({ x: i, y: pitchCenterY + hashMarkMidHeight / 2 - hashMarkLength / 2 }, { x: i,  y: pitchCenterY + hashMarkMidHeight / 2 +  hashMarkLength / 2});
            // Bottom
            addLine({ x: i, y: pitchHeight }, { x: i, y: pitchHeight - hashMarkLength });
        }
    }

    drawAllLines(ctx, scaleFactorWidth, scaleFactorHeight);
    drawPitchNumbers(ctx);

}
