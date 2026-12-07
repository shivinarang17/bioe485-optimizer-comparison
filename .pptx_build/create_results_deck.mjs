import fs from "node:fs/promises";
import path from "node:path";
import { Presentation, PresentationFile } from "@oai/artifact-tool";

const outputDir = path.resolve(".pptx_output_v2");
await fs.mkdir(outputDir, { recursive: true });

const navy = "#13294B";
const orange = "#E84A27";
const slate = "#5B6573";
const lightBlue = "#EAF0F7";
const paleOrange = "#FCE9E3";
const gray = "#F3F4F6";
const white = "#FFFFFF";
const fontTitle = "Spectral";
const fontBody = "Calibri";

const completed = [
  ["Adam", "0.001", "No", "49", "0.565", "0.659", "0.508", "0.535", "0.686", "0.536"],
  ["Adam", "0.001", "Yes", "45", "0.606", "0.694", "0.518", "0.569", "0.814", "0.450"],
  ["Adam", "0.01", "No", "13", "0.447", "0.568", "0.401", "0.513", "1.000", "0.000"],
  ["Adam", "0.01", "Yes", "1", "0.336", "0.500", "0.345", "0.513", "1.000", "0.000"],
  ["SGD", "0.001", "No", "50", "0.348", "0.553", "0.394", "0.513", "1.000", "0.000"],
  ["SGD", "0.001", "Yes", "22", "0.439", "0.552", "0.388", "0.513", "1.000", "0.000"],
  ["SGD", "0.01", "No", "50", "0.418", "0.572", "0.415", "0.513", "1.000", "0.000"],
  ["Momentum", "0.001", "No", "50", "0.417", "0.572", "0.415", "0.513", "1.000", "0.000"],
  ["Momentum", "0.001", "Yes", "50", "0.447", "0.565", "0.398", "0.514", "0.841", "0.246"],
];
const pending = [
  ["SGD", "0.01", "Yes"],
  ["Momentum", "0.01", "No"],
  ["Momentum", "0.01", "Yes"],
];

function box(slide, text, left, top, width, height, style = {}) {
  const shape = slide.shapes.add({
    geometry: "textbox",
    position: { left, top, width, height },
    fill: "none",
    line: { fill: "none", width: 0 },
  });
  shape.text = text;
  shape.text.style = {
    typeface: style.typeface ?? fontBody,
    fontSize: style.fontSize ?? 18,
    bold: style.bold ?? false,
    color: style.color ?? "#1B1F27",
    alignment: style.alignment ?? "left",
    verticalAlignment: style.verticalAlignment ?? "top",
    autoFit: "shrinkTextOnOverflow",
  };
  return shape;
}

function titleBar(slide, title) {
  slide.background.fill = white;
  const bar = slide.shapes.add({
    geometry: "rect",
    position: { left: 0, top: 0, width: 1280, height: 112 },
    fill: navy,
    line: { fill: navy, width: 0 },
  });
  box(slide, title, 40, 24, 1200, 66, {
    typeface: fontTitle,
    fontSize: 38,
    color: white,
    alignment: "center",
  });
}

function styleTable(table, headerFill = navy) {
  table.styleOptions = { headerRow: true, bandedRows: true };
  table.borders.assign({ style: "solid", fill: "#D6DCE5", width: 1 });
  for (let c = 0; c < table.columns.length; c++) {
    const cell = table.getCell(0, c);
    cell.fill = headerFill;
    cell.text.style = { typeface: fontBody, fontSize: 13, bold: true, color: white, alignment: "center" };
  }
  for (let r = 1; r < table.rows.length; r++) {
    for (let c = 0; c < table.columns.length; c++) {
      table.getCell(r, c).text.style = { typeface: fontBody, fontSize: 12, color: "#1B1F27", alignment: "center" };
    }
  }
}

const p = Presentation.create({ slideSize: { width: 1280, height: 720 } });

// Slide 1: convergence
{
  const slide = p.slides.add();
  titleBar(slide, "Results: Optimization and Convergence");
  box(slide, "Completed seed-485 runs", 48, 132, 350, 30, { fontSize: 22, bold: true, color: navy });
  box(slide, "Best validation AUPRC by configuration (%)", 465, 132, 700, 30, { fontSize: 22, bold: true, color: navy });

  const rows = [["Configuration", "Best epoch", "Val AUPRC", "Status"], ...completed.map(r => [
    `${r[0]} | ${r[1]} | ${r[2] === "Yes" ? "weighted" : "unweighted"}`,
    r[3], r[4], Number(r[3]) >= 49 ? "still improving" : Number(r[3]) <= 22 ? "plateaued" : "mostly converged",
  ])];
  const table = slide.tables.add({
    rows: rows.length, columns: 4, left: 48, top: 174, width: 420, height: 430,
    columnWidths: [180, 78, 76, 86], values: rows,
  });
  styleTable(table);
  const bestRow = 2;
  for (let c = 0; c < 4; c++) table.getCell(bestRow, c).fill = paleOrange;

  const chart = slide.charts.add("bar", {
    position: { left: 490, top: 174, width: 742, height: 340 },
    categories: completed.map(r => `${r[0]} ${r[1]} ${r[2] === "Yes" ? "W" : "U"}`),
    series: [{ name: "Validation AUPRC (%)", values: completed.map(r => Number(r[4]) * 100), fill: orange }],
    barOptions: { direction: "bar", grouping: "clustered", gapWidth: 28 },
    hasLegend: false,
    xAxis: { minimum: 0, maximum: 70, majorGridlines: { style: "solid", fill: "#E5E7EB", width: 1 }, numberFormatCode: "0" },
    yAxis: { textStyle: { fill: slate, fontSize: 12 } },
    dataLabels: { showValue: true, position: "outEnd", textStyle: { fill: "#1B1F27", fontSize: 12, bold: true } },
  });
  box(slide, "Prevalence baseline: AUPRC ≈ 34.5%", 520, 535, 680, 28, { fontSize: 16, color: slate, alignment: "center" });
  box(slide, "Adam at lr=0.001 shows the strongest validation performance. Adam at lr=0.01 quickly reaches the no-skill baseline.", 490, 590, 742, 54, { fontSize: 17, color: navy, bold: true, alignment: "center" });
  slide.speakerNotes.textFrame.setText("Preliminary seed-485 results. Three Momentum/SGD configurations remain, followed by repeated-seed analysis.");
}

// Slide 2: test performance
{
  const slide = p.slides.add();
  titleBar(slide, "Results: Held-Out Classification Performance");
  box(slide, "Test metrics from completed seed-485 runs", 48, 132, 800, 30, { fontSize: 22, bold: true, color: navy });
  const rows = [["Configuration", "AUROC", "AUPRC", "F1", "Sens.", "Spec."], ...completed.map(r => [
    `${r[0]} | ${r[1]} | ${r[2] === "Yes" ? "weighted" : "unweighted"}`,
    r[5], r[6], r[7], r[8], r[9],
  ])];
  const table = slide.tables.add({
    rows: rows.length, columns: 6, left: 48, top: 174, width: 840, height: 420,
    columnWidths: [250, 110, 110, 95, 110, 110], values: rows,
  });
  styleTable(table);
  for (let c = 0; c < 6; c++) table.getCell(2, c).fill = paleOrange;
  box(slide, "Current best completed configuration", 930, 170, 280, 28, { fontSize: 18, bold: true, color: navy, alignment: "center" });
  box(slide, "Adam\nlr = 0.001\nclass-weighted\n\nAUROC  0.694\nAUPRC  0.518\nF1      0.569", 930, 210, 280, 190, { fontSize: 23, bold: true, color: navy, alignment: "center" });
  box(slide, "Class weighting increased sensitivity but reduced specificity. Several weak runs predicted nearly every image as positive.", 900, 430, 330, 90, { fontSize: 17, color: slate, alignment: "center" });
  box(slide, "Preliminary: 9/12 seed-485 configurations complete. Final conclusions require the remaining runs and repeated seeds.", 80, 625, 1120, 34, { fontSize: 16, color: orange, bold: true, alignment: "center" });
  slide.speakerNotes.textFrame.setText("AUPRC is emphasized because the positive class is not the majority. The test set is reported after selecting the best validation-AUPRC checkpoint.");
}

const out = path.join(outputDir, "BIOE485_results_slides.pptx");
await (await PresentationFile.exportPptx(p)).save(out);
for (let i = 0; i < 2; i++) {
  const preview = await p.slides.getItem(i).export({ format: "png", scale: 1 });
  await fs.writeFile(path.join(outputDir, `slide-${i + 1}.png`), new Uint8Array(await preview.arrayBuffer()));
}
console.log(out);
