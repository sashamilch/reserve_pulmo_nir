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
  await assess("Класс модели:");
  const firstLabel=await page.getByText(/^(PNEUMONIA|NORMAL)$/).first().innerText();
  await page.locator('[data-testid="stHorizontalBlock"]').filter({hasText:"Просмотр снимка"}).last()
    .screenshot({path:path.join(out,"prediction.png"),animations:"disabled", timeout:10000});
  await page.getByText("Просмотр снимка",{exact:true}).scrollIntoViewIfNeeded(); await shot("case-result");
  const legacy=await page.getByText(/Модель tf_efficientnet_b2/).count()>0;
  const cam=page.getByRole("button",{name:legacy?"Показать Grad-CAM":"Сравнить с CNN и показать Grad-CAM"});
  await cam.click();
  const method="Grad-CAM";
  await page.getByText(/Grad-CAM · EfficientNet-B2 · (NORMAL|PNEUMONIA)/).waitFor();
  assert.equal(await page.getByText(/^(PNEUMONIA|NORMAL)$/).first().innerText(),firstLabel);
  const pair=page.locator('[data-testid="stHorizontalBlock"]').filter({hasText:"Исходная рентгенограмма"}).last();
  await pair.locator("img").nth(1).waitFor();
  await pair.screenshot({path:path.join(out,"cam.png"),animations:"disabled",timeout:15000});
  await page.getByRole("button",{name:"Заполнить демонстрационную анкету"}).click();
  await page.getByText("Оценка Рандомная",{exact:true}).waitFor();
  await page.getByText(/Пол: Женский.*Возраст, лет: 5/).first().waitFor();
  await page.getByText("Не согласен с моделью",{exact:true}).click();
  await page.getByText("Укажите основание несогласия в комментарии.",{exact:true}).waitFor();
  const comment="Проверка сценария несогласия. Требуется повторный просмотр снимка.";
  await page.getByRole("textbox",{name:"Комментарий врача"}).fill(comment);
  await page.getByRole("textbox",{name:"Комментарий врача"}).press("Tab");
  await page.locator("button:enabled").filter({hasText:"Сохранить протокол и снимок"}).waitFor();
  await select("case_07"); await assess("Класс модели:");
  const secondLabel=await page.getByText(/^(PNEUMONIA|NORMAL)$/).first().innerText();
  await page.getByText("Исходная рентгенограмма",{exact:true}).waitFor({state:"hidden"});
  await cam.click();
  await page.getByText(/Grad-CAM · EfficientNet-B2 · (NORMAL|PNEUMONIA)/).waitFor();
  assert.equal(await page.getByText(/^(PNEUMONIA|NORMAL)$/).first().innerText(),secondLabel);
  await page.getByText("Оценка модели",{exact:true}).scrollIntoViewIfNeeded(); await shot("case-second");
  await select("case_02");
  await page.waitForFunction(value=>[...document.querySelectorAll("textarea")].some(t=>t.value===value),comment,{timeout:15000});
  assert.equal(await page.getByRole("textbox",{name:"Комментарий врача"}).inputValue(),comment);
  await page.getByRole("button",{name:"Сохранить протокол и снимок"}).click();
  await page.getByText("Протокол сохранён в локальном архиве.",{exact:false}).waitFor();
  await page.getByRole("button",{name:/Скачать отчёт/}).scrollIntoViewIfNeeded(); await shot("review");
  const top = await page.getByText("Протокол врача",{exact:true}).first().boundingBox();
  const bottom = await page.getByRole("button",{name:/Скачать отчёт/}).boundingBox();
  await page.screenshot({path:path.join(out,"export.png"),animations:"disabled",
    clip:{x:115,y:Math.max(0,top.y-10),width:1020,height:bottom.y+bottom.height-top.y+20}});
  const download=page.waitForEvent("download");
  await page.getByRole("button",{name:/Скачать отчёт/}).click();
  await (await download).saveAs(path.join(out,"browser-case.zip"));
  await select(path.basename(negative)); await assess("Не удалось подтвердить тип снимка");
  assert.equal(await page.getByText("Класс модели:",{exact:false}).count(),0);
  await page.getByText("Не удалось подтвердить тип снимка",{exact:false}).scrollIntoViewIfNeeded(); await shot("rejected");
  await page.locator('[data-testid="stHorizontalBlock"]').filter({hasText:"Просмотр снимка"}).last()
    .screenshot({path:path.join(out,"gate.png"),animations:"disabled",timeout:10000});
  await select("broken"); await page.getByText("Не удалось прочитать файл",{exact:false}).waitFor();
  assert.equal(await page.getByRole("button",{name:"Сохранить протокол и снимок"}).count(),0);
  await shot("invalid-file");
  fs.writeFileSync(path.join(out,"ui.json"),JSON.stringify({cases:4,restored_comment:true,
    firstLabel,secondLabel,legacy,method,disagreement_review:true, foreign_rejected:true, corrupted_rejected:true,
    downloaded:true},null,2));
 } catch(error) {await shot("browser-debug");console.error((await page.locator("body").innerText()).slice(-1800));throw error}
 finally {await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
