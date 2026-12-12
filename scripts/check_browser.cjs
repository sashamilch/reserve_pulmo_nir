const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const [manual, negative, output, address = "http://127.0.0.1:8501"] = process.argv.slice(2);
if (!manual || !negative || !output) throw Error("Usage: node scripts/check_browser.cjs MANUAL_DIR NEGATIVE_PNG OUTPUT_DIR [UI_URL]");
const out = path.resolve(output); fs.mkdirSync(out, {recursive:true});
(async () => {
 const browser = await chromium.launch({executablePath:process.env.CHROME_BIN || chromium.executablePath(), headless:true});
 const page = await browser.newPage({viewport:{width:1250,height:940},locale:"ru-RU"});
 const shot = async name=>page.screenshot({path:path.join(out,name+".png"), animations:"disabled"});
 const select = async name=>{
    await page.getByText(new RegExp("^\\d+\\. "+name)).click();
    if(name==="broken") await page.getByText("Не удалось прочитать файл",{exact:false}).waitFor();
    else await page.getByText(new RegExp("^"+name+".*пикселей")).waitFor();
 };
 const assess = async expected=>{
   await page.getByText("Подтверждаю детский возраст", {exact:false}).first().click();
   await page.getByRole("button",{name:"Проверить снимок",exact:true}).click();
   await page.getByText(expected,{exact:false}).first().waitFor({timeout:60000});
 };
 try {
  await page.goto(address); const upload=page.locator('input[type=file]');
  await upload.waitFor({state:"attached",timeout:60000}); await shot("home");
  fs.writeFileSync(path.join(out,"broken.png"),"broken");
  await upload.setInputFiles([path.join(manual,"case_02.jpeg"),path.join(manual,"case_07.jpeg"),
      negative,path.join(out,"broken.png")]);
  await assess("Класс модели:"); await page.getByText("PNEUMONIA",{exact:true}).waitFor();
  await page.getByText("Просмотр снимка",{exact:true}).scrollIntoViewIfNeeded(); await shot("case-error");
  await page.getByRole("button",{name:"Показать карту вклада"}).click();
  await page.getByText("Карта CAM для класса PNEUMONIA",{exact:false}).waitFor();
  await page.getByText("Карта CAM для класса PNEUMONIA",{exact:false}).scrollIntoViewIfNeeded(); await shot("cam");
  await page.getByRole("button",{name:"Заполнить демонстрационную анкету"}).click();
  await page.getByText("Оценка Рандомная",{exact:true}).waitFor();
  await page.getByText(/Пол: Женский.*Возраст, лет: 5/).first().waitFor();
  await page.getByText("Не согласен с моделью",{exact:true}).click();
  await page.getByText("Укажите основание несогласия в комментарии.",{exact:true}).waitFor();
  const comment="Учебный пример: исходная метка NORMAL, модель выбрала PNEUMONIA. Требуется повторный просмотр.";
  await page.getByRole("textbox",{name:"Комментарий врача"}).fill(comment);
  await page.getByRole("textbox",{name:"Комментарий врача"}).press("Tab");
  await page.getByRole("button",{name:"Сохранить протокол и снимок",disabled:false}).waitFor();
  await select("case_07"); await assess("Класс модели:"); await page.getByText("NORMAL",{exact:true}).waitFor();
  await page.getByText("Оценка модели",{exact:true}).scrollIntoViewIfNeeded(); await shot("case-normal");
  await select("case_02");
  assert.equal(await page.getByRole("textbox",{name:"Комментарий врача"}).inputValue(),comment);
  await page.getByRole("button",{name:"Сохранить протокол и снимок"}).click();
  await page.getByText("Протокол сохранён в локальном архиве.",{exact:false}).waitFor();
  await page.getByRole("button",{name:/Скачать отчёт/}).scrollIntoViewIfNeeded(); await shot("review");
  const download=page.waitForEvent("download");
  await page.getByRole("button",{name:/Скачать отчёт/}).click();
  await (await download).saveAs(path.join(out,"browser-case.zip"));
  await select(path.basename(negative)); await assess("Не удалось подтвердить тип снимка");
  assert.equal(await page.getByText("Класс модели:",{exact:false}).count(),0);
  await page.getByText("Не удалось подтвердить тип снимка",{exact:false}).scrollIntoViewIfNeeded(); await shot("rejected");
  await select("broken"); await page.getByText("Не удалось прочитать файл",{exact:false}).waitFor();
  assert.equal(await page.getByRole("button",{name:"Сохранить протокол и снимок"}).count(),0);
  await shot("invalid-file");
  fs.writeFileSync(path.join(out,"ui.json"),JSON.stringify({cases:4,restored_comment:true,
    valid_normal:true, false_positive_review:true, foreign_rejected:true, corrupted_rejected:true,
    downloaded:true},null,2));
 } catch(error) {await shot("browser-debug");console.error((await page.locator("body").innerText()).slice(-1800));throw error}
 finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
