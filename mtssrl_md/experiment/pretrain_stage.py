import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.cuda.amp import GradScaler
from tqdm import tqdm
from typing import Optional, Sequence
import wandb

def _gather_and_merge_for_uid(
    dataset_id, uid, positions, x_1, x_2, origin_x, tprime, anchor2, band_signal,
    channel_dropout, channel_mergers
    ):

    mask = (dataset_id == uid)
    idx = mask.nonzero(as_tuple=True)[0]

    pos = torch.stack([positions[i] for i in idx])
    x1  = torch.stack([x_1[i] for i in idx])
    x2  = torch.stack([x_2[i] for i in idx])
    ox  = torch.stack([origin_x[i] for i in idx])
    tp  = torch.stack([tprime[i] for i in idx])
    a2  = torch.stack([anchor2[i] for i in idx])
    bs  = torch.stack([band_signal[i] for i in idx])

    if channel_dropout is not None:
        x1 = channel_dropout(x1, pos); x2 = channel_dropout(x2, pos)
        ox = channel_dropout(ox, pos); tp = channel_dropout(tp, pos)
        a2 = channel_dropout(a2, pos); bs = channel_dropout(bs, pos)

    m = channel_mergers[int(uid)]
    x1, _, _ = m(x1, pos); x2, _, _ = m(x2, pos)
    ox, _, _ = m(ox, pos); tp, _, _ = m(tp, pos)
    a2, _, _ = m(a2, pos); bs, _, _ = m(bs, pos)

    return x1, x2, ox, tp, a2, bs

def _align_for_uid(
    dataset_id, uid, signal, positions,
    channel_dropout, channel_mergers
    ):
    mask = (dataset_id == uid)
    idx = mask.nonzero(as_tuple=True)[0]

    pos = torch.stack([positions[i] for i in idx])
    sig  = torch.stack([signal[i] for i in idx])

    if channel_dropout is not None:
        sig = channel_dropout(sig, pos)

    m = channel_mergers[int(uid)]
    sig, _, _ = m(sig, pos)

    return sig


def pretrain_multi_task(
            model: nn.Module,
            pretrain_dataset,
            dataloader,
            val_dataloader,
            epochs: int,
            optimizer: torch.optim.Optimizer,
            device: torch.device,
            loss_mode: str,
            loss_fn: nn.Module,
            multi_dataset: bool, 
            channel_mergers: Sequence[nn.Module],
            channel_dropout: Optional[nn.Module] = None,
            lr_patience: int = 10,
            backup_path: Optional[str] = None,
            ) -> None:
    
    model.to(device)
    loss_fn.to(device)
    if multi_dataset == True:
        for merger in channel_mergers:
            merger.to(device)
        if channel_dropout is not None:
            channel_dropout.to(device)

    use_amp = True 
    device_type = 'cuda' if (torch.cuda.is_available() and device.type == 'cuda') else 'cpu'
    scaler = GradScaler(enabled=use_amp, init_scale=2.0**8)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=lr_patience)

    for epoch in range(epochs):
        
        # ===== Training Stage =====
        epoch_loss = 0
        batch_num = len(dataloader)
        model.train()
        loss_fn.train()
        if multi_dataset == True:
            for merger in channel_mergers:
                merger.train()
            if channel_dropout is not None:
                channel_dropout.train()

        train_pbar = tqdm(dataloader, desc=f"Train epoch={epoch}", position=0, leave=True)
        
        for i, data in enumerate(train_pbar):

            if multi_dataset == True:
                positions = [p.to(device) for p in data[0]]
                x_1 = [x.to(device).float() for x in data[2]]
                x_2 = [x.to(device).float() for x in data[3]]
                tprime =[x.to(device).float() for x in data[4]]
                anchor2 = [x.to(device).float() for x in data[5]]
                band_signal = [x.to(device).float() for x in data[7]]
                origin_x = [x.to(device).float() for x in data[9]]
                ts_label = data[6].to(device)
                band_label = data[8].to(device)

                dataset_id = data[1]
                unique_ids = torch.unique(dataset_id)  
                
                x1_list, x2_list, ox_list, tp_list, a2_list, bs_list = [], [], [], [], [], []
                for uid in unique_ids:
                    x1_u, x2_u, ox_u, tp_u, a2_u, bs_u = _gather_and_merge_for_uid(
                        dataset_id, uid, positions, x_1, x_2, origin_x, tprime, anchor2, band_signal,
                        channel_dropout, channel_mergers
                    )
                    x1_list.append(x1_u); x2_list.append(x2_u); ox_list.append(ox_u)
                    tp_list.append(tp_u); a2_list.append(a2_u); bs_list.append(bs_u)

                x_1 = torch.cat(x1_list, dim=0)
                x_2 = torch.cat(x2_list, dim=0)
                origin_x = torch.cat(ox_list, dim=0)
                tprime = torch.cat(tp_list, dim=0)
                anchor2 = torch.cat(a2_list, dim=0)
                band_signal = torch.cat(bs_list, dim=0)

            else:
                x_1, x_2, tprime, anchor2, ts_label, band_signal, band_label, origin_x = data[2].to(device).float(), data[3].to(device).float(), data[4].to(device).float(), data[5].to(device).float(), data[6].to(device), data[7].to(device).float(), data[8].to(device), data[9].to(device).float()

            with torch.autocast(device_type=device_type, enabled=use_amp):
                aug_cont_loss, ts_loss, fbm_loss = model(x_1, x_2, origin_x, tprime, anchor2, ts_label, band_signal, band_label)
                if loss_mode == 'uncertainty':
                    loss = loss_fn(aug_cont_loss, ts_loss, fbm_loss)
                elif loss_mode == 'equal':
                    loss = sum([aug_cont_loss, ts_loss, fbm_loss]) / len([aug_cont_loss, ts_loss, fbm_loss])

            train_pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if multi_dataset == True:
                for merger in channel_mergers:
                    torch.nn.utils.clip_grad_norm_(merger.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            epoch_loss += loss.item()

        train_loss = epoch_loss/batch_num
       
        train_pbar.close()

        # ===== Validation Stage =====
        val_loss, val_total_loss = 0, 0
        val_batch_num = len(val_dataloader)
        model.eval()
        loss_fn.eval()
        if multi_dataset == True:
            for merger in channel_mergers: 
                merger.eval()
            if channel_dropout is not None:
                channel_dropout.eval()

        val_pbar = tqdm(val_dataloader, desc=f"Val epoch={epoch}", position=0, leave=True)

        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=use_amp):
            for i, data in enumerate(val_pbar):
            
                if multi_dataset == True:
                    positions = [p.to(device) for p in data[0]]
                    x_1 = [x.to(device).float() for x in data[2]]
                    x_2 = [x.to(device).float() for x in data[3]]
                    tprime =[x.to(device).float() for x in data[4]]
                    anchor2 = [x.to(device).float() for x in data[5]]
                    band_signal = [x.to(device).float() for x in data[7]]
                    origin_x = [x.to(device).float() for x in data[9]]
                    ts_label = data[6].to(device)
                    band_label = data[8].to(device)

                    dataset_id = data[1]
                    unique_ids = torch.unique(dataset_id) 

                    x1_list, x2_list, ox_list, tp_list, a2_list, bs_list = [], [], [], [], [], []
                    for uid in unique_ids:
                        x1_u, x2_u, ox_u, tp_u, a2_u, bs_u = _gather_and_merge_for_uid(
                            dataset_id, uid, positions, x_1, x_2, origin_x, tprime, anchor2, band_signal,
                            channel_dropout, channel_mergers
                        )
                        x1_list.append(x1_u); x2_list.append(x2_u); ox_list.append(ox_u)
                        tp_list.append(tp_u); a2_list.append(a2_u); bs_list.append(bs_u)

                    x_1 = torch.cat(x1_list, dim=0)
                    x_2 = torch.cat(x2_list, dim=0)
                    origin_x = torch.cat(ox_list, dim=0)
                    tprime = torch.cat(tp_list, dim=0)
                    anchor2 = torch.cat(a2_list, dim=0)
                    band_signal = torch.cat(bs_list, dim=0)
                else:
                    x_1, x_2, tprime, anchor2, ts_label, band_signal, band_label, origin_x = data[2].to(device).float(), data[3].to(device).float(), data[4].to(device).float(), data[5].to(device).float(), data[6].to(device), data[7].to(device).float(), data[8].to(device), data[9].to(device).float()


                aug_cont_loss, ts_loss, fbm_loss = model(x_1, x_2, origin_x, tprime, anchor2, ts_label, band_signal, band_label)
                if loss_mode == 'uncertainty':
                    loss = loss_fn(aug_cont_loss, ts_loss, fbm_loss)
                elif loss_mode == 'equal':
                    loss = sum([aug_cont_loss, ts_loss, fbm_loss]) / len([aug_cont_loss, ts_loss, fbm_loss])
                
                val_pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})
                val_loss += loss.item()

        val_total_loss = val_loss / val_batch_num
        val_pbar.close()
        
        scheduler.step(val_total_loss)
        current_lr = optimizer.param_groups[0]['lr']

        log_dict = {'val_loss': val_total_loss, 'train_loss': train_loss, 'learning_rate': current_lr}
        wandb.log(log_dict)

        if backup_path is not None:
            model_path = f'{backup_path}/model_{epoch}.pt'
            torch.save(model.state_dict(), model_path)
            loss_fn_path = f'{backup_path}/loss_fn_{epoch}.pt'
            torch.save(loss_fn.state_dict(), loss_fn_path)
            if multi_dataset == True and channel_mergers is not None:
                for i, merger in enumerate(channel_mergers):
                    merger_path = f'{backup_path}/merger_{pretrain_dataset[i]}_{epoch}.pt'
                    torch.save(merger.state_dict(), merger_path)

def pretrain_single_task(
            model: nn.Module,
            pretrain_dataset,
            dataloader,
            val_dataloader,
            epochs: int,
            optimizer: torch.optim.Optimizer,
            device: torch.device,
            task: str,
            loss_fn: nn.Module,
            channel_mergers: Sequence[nn.Module],
            channel_dropout: Optional[nn.Module] = None,
            lr_patience: int = 10,
            backup_path: Optional[str] = None,
            ) -> None:

    model.to(device)
    for merger in channel_mergers:
        merger.to(device)
    if channel_dropout is not None:
        channel_dropout.to(device)

    use_amp = True 
    device_type = 'cuda' if (torch.cuda.is_available() and device.type == 'cuda') else 'cpu'
    scaler = GradScaler(enabled=use_amp, init_scale=2.0**8)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=lr_patience)


    for epoch in range(epochs):
        # ===== Training Stage =====
        epoch_loss = 0
        batch_num = len(dataloader)
        model.train()
        for merger in channel_mergers:
            merger.train()
        if channel_dropout is not None:
            channel_dropout.train()

        train_pbar = tqdm(dataloader, desc=f"Train epoch={epoch}", position=0, leave=True)

        for i, data in enumerate(train_pbar):
            if task == 'AUG': 
                positions = [p.to(device) for p in data[0]]
                x_1 = [x.to(device).float() for x in data[2]]
                x_2 = [x.to(device).float() for x in data[3]]
            
                dataset_id = data[1]
                unique_ids = torch.unique(dataset_id)

                x1_list, x2_list = [], []
                for uid in unique_ids:
                    x1_u = _align_for_uid( dataset_id, uid, x_1, positions, channel_dropout, channel_mergers)
                    x2_u = _align_for_uid( dataset_id, uid, x_2, positions, channel_dropout, channel_mergers)
                    x1_list.append(x1_u)
                    x2_list.append(x2_u)

                x_1 = torch.cat(x1_list, dim=0)
                x_2 = torch.cat(x2_list, dim=0)

            elif task == 'TS':
                positions = [p.to(device) for p in data[0]]
                tprime =[x.to(device).float() for x in data[4]]
                anchor2 = [x.to(device).float() for x in data[5]]
                origin_x = [x.to(device).float() for x in data[9]]
                ts_label = data[6].to(device)

                dataset_id = data[1]
                unique_ids = torch.unique(dataset_id)  
                
                ox_list, tp_list, a2_list = [], [], []
                for uid in unique_ids:
                    ox_u = _align_for_uid( dataset_id, uid, origin_x, positions, channel_dropout, channel_mergers)
                    tp_u = _align_for_uid( dataset_id, uid, tprime, positions, channel_dropout, channel_mergers)
                    a2_u = _align_for_uid( dataset_id, uid, anchor2, positions, channel_dropout, channel_mergers)
                    ox_list.append(ox_u)
                    tp_list.append(tp_u)
                    a2_list.append(a2_u)

                origin_x = torch.cat(ox_list, dim=0)
                tprime = torch.cat(tp_list, dim=0)
                anchor2 = torch.cat(a2_list, dim=0)

            elif task == 'FBM':

                positions = [p.to(device) for p in data[0]]
                band_signal = [x.to(device).float() for x in data[7]]
                band_label = data[8].to(device)

                dataset_id = data[1]
                unique_ids = torch.unique(dataset_id)  
                
                bs_list = []
                for uid in unique_ids:
                    bs_u = _align_for_uid( dataset_id, uid, band_signal, positions, channel_dropout, channel_mergers)
                    bs_list.append(bs_u)

                band_signal = torch.cat(bs_list, dim=0)

            with torch.autocast(device_type=device_type, enabled=use_amp):
                if task == 'AUG': 
                    out_1, out_2 = model(x_1, x_2)
                    loss = loss_fn(out_1, out_2)
                elif task == 'TS':
                    y_pred = model(origin_x, tprime, anchor2)
                    y_pred = y_pred.squeeze(dim=1) 
                    loss = loss_fn(y_pred, ts_label)
                elif task == 'FBM':
                    out = model(band_signal)
                    loss = loss_fn(out, band_label)

            train_pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            for merger in channel_mergers:
                torch.nn.utils.clip_grad_norm_(merger.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            epoch_loss += loss.item() 

        train_loss = epoch_loss/batch_num

        train_pbar.close()

        # ===== Validation =====
        val_loss, val_total_loss = 0, 0
        val_batch_num = len(val_dataloader)
        model.eval()
        for merger in channel_mergers: 
            merger.eval()
        if channel_dropout is not None:
            channel_dropout.eval()

        val_pbar = tqdm(val_dataloader, desc=f"Val epoch={epoch}", position=0, leave=True)

        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=use_amp):
            for i, data in enumerate(val_pbar):

                if task == 'AUG': 
                    positions = [p.to(device) for p in data[0]]
                    x_1 = [x.to(device).float() for x in data[2]]
                    x_2 = [x.to(device).float() for x in data[3]]
                
                    dataset_id = data[1]
                    unique_ids = torch.unique(dataset_id)

                    x1_list, x2_list = [], []
                    for uid in unique_ids:
                        x1_u = _align_for_uid( dataset_id, uid, x_1, positions, channel_dropout, channel_mergers)
                        x2_u = _align_for_uid( dataset_id, uid, x_2, positions, channel_dropout, channel_mergers)
                        x1_list.append(x1_u)
                        x2_list.append(x2_u)

                    x_1 = torch.cat(x1_list, dim=0)
                    x_2 = torch.cat(x2_list, dim=0)

                elif task == 'TS':
                    positions = [p.to(device) for p in data[0]]
                    tprime =[x.to(device).float() for x in data[4]]
                    anchor2 = [x.to(device).float() for x in data[5]]
                    origin_x = [x.to(device).float() for x in data[9]]
                    ts_label = data[6].to(device)

                    dataset_id = data[1]
                    unique_ids = torch.unique(dataset_id)  
                    
                    ox_list, tp_list, a2_list = [], [], []
                    for uid in unique_ids:
                        ox_u = _align_for_uid( dataset_id, uid, origin_x, positions, channel_dropout, channel_mergers)
                        tp_u = _align_for_uid( dataset_id, uid, tprime, positions, channel_dropout, channel_mergers)
                        a2_u = _align_for_uid( dataset_id, uid, anchor2, positions, channel_dropout, channel_mergers)
                        ox_list.append(ox_u)
                        tp_list.append(tp_u)
                        a2_list.append(a2_u)

                    origin_x = torch.cat(ox_list, dim=0)
                    tprime = torch.cat(tp_list, dim=0)
                    anchor2 = torch.cat(a2_list, dim=0)

                elif task == 'FBM':

                    positions = [p.to(device) for p in data[0]]
                    band_signal = [x.to(device).float() for x in data[7]]
                    band_label = data[8].to(device)

                    dataset_id = data[1]
                    unique_ids = torch.unique(dataset_id)  
                    
                    bs_list = []
                    for uid in unique_ids:
                        bs_u = _align_for_uid( dataset_id, uid, band_signal, positions, channel_dropout, channel_mergers)
                        bs_list.append(bs_u)

                    band_signal = torch.cat(bs_list, dim=0)

                if task == 'AUG': 
                    out_1, out_2 = model(x_1, x_2)
                    loss = loss_fn(out_1, out_2)
                elif task == 'TS':
                    y_pred = model(origin_x, tprime, anchor2)
                    y_pred = y_pred.squeeze(dim=1)
                    loss = loss_fn(y_pred, ts_label)
                elif task == 'FBM':
                    out = model(band_signal)
                    loss = loss_fn(out, band_label)

                val_pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})

                val_loss += loss.item()        

        val_total_loss = val_loss / val_batch_num
        
        val_pbar.close()

        scheduler.step(val_total_loss)
        current_lr = optimizer.param_groups[0]['lr']

        log_dict = {'val_loss': val_total_loss, 'train_loss': train_loss, 'learning_rate': current_lr}
        wandb.log(log_dict)

        if backup_path is not None:
            model_path = f'{backup_path}/model_{epoch}.pt'
            torch.save(model.state_dict(), model_path)
            loss_fn_path = f'{backup_path}/loss_fn_{epoch}.pt'
            torch.save(loss_fn.state_dict(), loss_fn_path)
            if channel_mergers is not None:
                for i, merger in enumerate(channel_mergers):
                    merger_path = f'{backup_path}/merger_{pretrain_dataset[i]}_{epoch}.pt'
                    torch.save(merger.state_dict(), merger_path)
