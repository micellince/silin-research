// Optional offline local browser test. Supply playwright in NODE_PATH.
const {chromium}=require("playwright"), {pathToFileURL}=require("node:url"),assert=require("node:assert");
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',headless:true});
 try{
 const page=await browser.newPage({offline:true,viewport:{width:1240,height:920}});
 const errors=[]; page.on('pageerror',err=>errors.push(String(err)));
 await page.goto(pathToFileURL(__dirname+'/index.html').href);
 await page.waitForSelector('.person');
 await page.evaluate(()=>{for(let i=1;i<=100;i++){show(i);if(document.querySelectorAll('article').length!==2)throw Error(i)}});
 for(const width of [1240,375]){
 await page.setViewportSize({width,height:950});
 await page.click('button[data-start="81"]');
 assert.equal(await page.locator('#num').textContent(),'81');
 const n=await page.locator('.pick').first().innerHTML();
 await page.click('button[data-depth="1"]');
 assert.notEqual(n,await page.locator('.pick').first().innerHTML());
 await page.click('button[data-depth="3"]');
 await page.click('#next');
 assert.equal(await page.locator('#num').textContent(),'82');
 assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
 if(process.env.SHOT) await page.screenshot({path:process.env.SHOT+'/'+width+'.png',fullPage:true});
 await page.locator('.pick').first().press('ArrowRight');
 await page.locator('nav button').last().click();
 assert.equal(await page.locator('#body tr').count(),32);
 await page.locator('#head button').first().click();
 assert((await page.locator('#body tr').first().innerText()).includes("75.0%"));
 await page.locator('nav button').first().click();
 }
 assert.deepEqual(errors,[]);console.log("UI: 100 turns, 32 rows, 3 steps, desktop & phone OK");
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
